"""Evaluate an existing case with a multi-camera policy and world model."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path

from benchmark_interfaces import resolve_factory
from closed_loop.evaluation.benchmark_data import case_path
from closed_loop.evaluation.deployment import (
    BUILTINS, adapter_definition, load_deployment, require_vlm, validate_driveforge_paths, validate_opendwm_paths,
)
from closed_loop.evaluation.multiview import WAYMO_VIEWS, evaluate_case, load_camera_profile
from closed_loop.evaluation.trajectory_policy import validate_settings as validate_trajectory
from closed_loop.runtime.artifacts import read, write
from closed_loop.runtime.config import ROOT, read_runtime_json


def load_case(args):
    data_root = getattr(args, 'data_root', None)
    path = (args.case_manifest or case_path(data_root or args.store/'benchmark', args.case_id)).resolve()
    if not path.is_file():
        raise ValueError(f'case manifest does not exist: {path}')
    manifest = read(path)
    if not isinstance(manifest, dict) or not manifest.get('active'):
        raise ValueError('case manifest must have active: true')
    if args.case_id and manifest.get('id', args.case_id) != args.case_id:
        raise ValueError(f'case ID in manifest does not match {args.case_id}: {path}')
    if args.case_id and not data_root:
        manifest.setdefault('multiview_camera_profile', str(args.store.resolve()/'simwam_evaluations/cases'/
            args.case_id/'source/multiview/opendwm_camera_profile.json'))
    for field in ('source_episode', 'multiview_camera_profile', 'original_source_episode'):
        value = manifest.get(field)
        if not value and field == 'original_source_episode':
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'case manifest requires a path for {field}')
        asset = (path.parent/value).resolve()
        if field != 'original_source_episode' and not asset.is_file():
            raise ValueError(f'case {field} does not exist: {asset}')
        manifest[field] = str(asset)
    manifest.setdefault('id', args.case_id)
    return manifest


def check_case(manifest, views, opendwm, *, check_episode=False, online_actors=False):
    path = manifest['multiview_camera_profile']
    try:
        profile, cameras = load_camera_profile(path, views)
    except (KeyError, IndexError, TypeError, AttributeError, ValueError) as error:
        raise ValueError(f'invalid camera profile {path}: {error}') from error
    if opendwm:
        order = [name.removeprefix('CAM_').lower() for name in profile['camera_order']]
        mask = profile.get('crossview_mask')
        if views != WAYMO_VIEWS or len(order) != len(views) or set(order) != set(views):
            raise ValueError('OpenDWM requires the five Waymo cameras; request them in order: ' + ', '.join(WAYMO_VIEWS))
        if not isinstance(mask, list) or len(mask) != len(order) or any(
                not isinstance(row, list) or len(row) != len(order) for row in mask):
            raise ValueError('OpenDWM camera profile requires a 5 × 5 crossview_mask')
    image_hashes = (manifest.get('provenance') or {}).get('camera_images_sha256', {}) if check_episode else {}
    for name, camera in cameras.items():
        image = camera['source_image_path']
        if not image or not Path(image).is_file():
            raise ValueError(f'case has no first-frame image for {name}: {image}')
        expected_hash = image_hashes.get(f'CAM_{name.upper()}')
        if expected_hash and hashlib.sha256(Path(image).read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f'first-frame image checksum does not match for {name}: {image}')
    if check_episode:
        from closed_loop.simulation.driving_replay import replay_environment

        source = Path(manifest['source_episode'])
        try:
            saved = read(source)
            if not saved.get('records'):
                raise ValueError('source episode has no execution records')
            env = replay_environment(saved, episode_path=source)
            for spec in getattr(env, 'multi_specs', {}).values():
                if native := spec.get('native_policy'):
                    from closed_loop.compatibility.native_control import check_dynamics
                    check_dynamics(native['dynamics_path'], native['dynamics_sha256'])
                    if online_actors:
                        from closed_loop.compatibility.native_actor import check_online_assets
                        check_online_assets(native['skill'])
        except (OSError, KeyError, TypeError, AttributeError, ValueError, ImportError) as error:
            raise ValueError(f'cannot load source episode {source}: {error}') from error


def find_factory(role, definition):
    reference = definition['factory']
    try:
        return resolve_factory(reference)
    except (ImportError, AttributeError, TypeError) as error:
        raise ValueError(f'{role} factory {reference}: {error}. Install its package in this Python environment.') from error


def start_adapter(role, factory, definition, stack):
    try:
        adapter = factory(definition['settings'])
    except (ImportError, KeyError, OSError, TypeError, ValueError) as error:
        raise ValueError(f'{role} factory {definition["factory"]} could not initialize: {error}') from error
    close = getattr(adapter, 'close', None)
    if callable(close):
        stack.callback(close)
    methods = ('reset', 'close')
    if role == 'policy':
        methods += ('act',)
    elif getattr(adapter, 'block_mode', False):
        methods += ('generate_block', 'next_control_period_s')
        period = getattr(adapter, 'camera_period_s', None)
        if isinstance(period, bool) or not isinstance(period, (int, float)) or not math.isfinite(period) or period <= 0:
            raise ValueError('block world model requires a positive finite camera_period_s')
    else:
        methods += ('generate',)
    for name in methods:
        if not callable(getattr(adapter, name, None)):
            raise ValueError(f'{role} factory {definition["factory"]} must supply {name}()')
    return adapter


def main(argv=None):
    parser = argparse.ArgumentParser(prog='driveverse evaluate', description=__doc__)
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument('--data-root', type=Path, help='unpacked benchmark data directory; use with --case-id')
    storage.add_argument('--store', type=Path, default=ROOT/'output/dataset_review', help=argparse.SUPPRESS)
    case = parser.add_mutually_exclusive_group(required=True)
    case.add_argument('--case-id')
    case.add_argument('--case-manifest', type=Path)
    parser.add_argument('--deployment', type=Path, help='evaluation profile with policy, world model and Actor settings')
    parser.add_argument('--check', action='store_true', help='check local case assets and adapters without model inference')
    parser.add_argument('--out', type=Path, help='run directory (required unless using --check)')
    parser.add_argument('--policy-config', type=Path)
    parser.add_argument('--world-model-config', type=Path)
    parser.add_argument('--smoke', action='store_true', help='use the constant policy and geometry renderer by default')
    parser.add_argument('--duration-s', type=float)
    parser.add_argument('--acceleration', type=float, default=0.)
    parser.add_argument('--timing-config', type=Path, help='optional independent camera/policy clocks')
    parser.add_argument('--actor-mode', choices=('online', 'recorded'),
                        help='defaults to online for evaluation and recorded for --smoke')
    parser.add_argument('--actor-config', type=Path, help='online Actor settings overrides (JSON)')
    args = parser.parse_args(argv)
    if args.data_root and not args.case_id:
        parser.error('--data-root requires --case-id')
    if not args.check and not args.out:
        parser.error('--out is required for an evaluation run')
    if args.smoke and args.deployment:
        parser.error('choose --smoke or --deployment (use configs/evaluation_cpu.json for the CPU profile)')
    if args.duration_s is not None and (not math.isfinite(args.duration_s) or args.duration_s <= 0):
        parser.error('--duration-s must be positive and finite')
    try:
        profile = load_deployment(args.deployment)
        parent = args.deployment.resolve().parent if args.deployment else Path.cwd()
        definitions = {}
        for role, path, smoke in (
                ('policy', args.policy_config, {'adapter': 'constant', 'settings': {'acceleration_mps2': args.acceleration}}),
                ('world_model', args.world_model_config, 'geometry')):
            value = read_runtime_json(path) if path else profile.get(role)
            if value is None and not args.smoke:
                raise ValueError(f'configure {role} in --deployment or provide --{role.replace("_", "-")}-config')
            definitions[role] = adapter_definition(role, value if value is not None else smoke, parent)
        views = profile.get('views', WAYMO_VIEWS)
        actor_settings = dict(profile.get('actor', {}))
        profile_mode = actor_settings.pop('mode', 'recorded' if args.smoke else 'online')
        actor_mode = args.actor_mode or profile_mode
        if args.actor_config and actor_mode == 'online':
            overrides = read_runtime_json(args.actor_config)
            if not isinstance(overrides, dict):
                raise ValueError('--actor-config must contain a JSON object')
            actor_settings.update(overrides)
        if actor_mode == 'online' and (args.deployment or (args.check and actor_settings.get('config_prefix'))):
            require_vlm({'config_prefix': 'DRIVING', **actor_settings})
        policy_def = definitions['policy']
        world_def = definitions['world_model']
        planner_ref = None
        if policy_def['factory'] == BUILTINS['policy']['trajectory']:
            planner_ref = validate_trajectory(policy_def['settings'], views)
            if args.check:
                find_factory('trajectory planner', {'factory': planner_ref})
        if policy_def['factory'] == BUILTINS['policy']['vlm'] and (args.deployment or args.check):
            require_vlm({'config_prefix': 'DRIVING', **policy_def['settings']})
        manifest = load_case(args)
        opendwm = world_def['factory'] == BUILTINS['world_model']['opendwm']
        driveforge = world_def['factory'] == BUILTINS['world_model']['driveforge']
        if args.deployment or args.check:
            check_case(manifest, views, opendwm, check_episode=args.check, online_actors=actor_mode == 'online')
        if args.check and opendwm:
            validate_opendwm_paths(world_def['settings'], check_assets=True)
        if args.check and driveforge:
            validate_driveforge_paths(world_def['settings'], check_assets=True)
        timing = read(args.timing_config) if args.timing_config else None
        factories = {role: find_factory(role, definition) for role, definition in definitions.items()}
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))

    summary = dict(case_id=manifest.get('id'), views=views, actor_mode=actor_mode,
                   policy_factory=policy_def['factory'], world_model_factory=world_def['factory'])
    if planner_ref:
        summary['planner_factory'] = planner_ref
    if args.check:
        print(json.dumps(dict(status='checked', **summary), indent=2))
        return

    write(args.out/'run_request.json', dict(summary, source_episode=manifest['source_episode'],
        duration_s=args.duration_s, deployment=str(args.deployment.resolve()) if args.deployment else None,
        policy_config=str(args.policy_config.resolve()) if args.policy_config else None,
        actor_config=str(args.actor_config.resolve()) if args.actor_config else None,
        actor_role={key: actor_settings[key] for key in ('model', 'config_prefix') if key in actor_settings
                    and actor_mode == 'online'},
        world_model_config=str(args.world_model_config.resolve()) if args.world_model_config else None))
    with ExitStack() as stack:
        try:
            policy = start_adapter('policy', factories['policy'], policy_def, stack)
            world_model = start_adapter('world_model', factories['world_model'], world_def, stack)
        except (OSError, ValueError, TypeError) as error:
            parser.error(str(error))
        result = evaluate_case(dict(case=manifest, views=views, output_dir=str(args.out.resolve()),
            duration_s=args.duration_s, timing=timing, actor_mode=actor_mode, actor_settings=actor_settings or None,
            diagnostic=args.smoke or not bool(getattr(world_model, 'generated', True))),
            policy, world_model)
    print({key: result[key] for key in ('status', 'purpose', 'generated', 'elapsed_s', 'collision', 'progress_m')})


if __name__ == '__main__':
    main()
