"""Replay an action log without calling a model, checking every recorded state."""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from closed_loop.simulation.interactive_env import InteractiveConfig, create_interactive_env


def archived_visibility_identity(episode,path):
    """Recompute an old hash using its saved visibility annotations only.

    State bytes, route, physical roster and composition still come from the
    current verified assets. An archived scene never supplies motion truth.
    """
    snapshots=Path(path).parent/'world_model'
    for scene_path in snapshots.glob('*/scene.json'):
        scene=json.loads(scene_path.read_text())
        if scene.get('scene_id')!=episode['scene_id']:continue
        old_roster={a['id']:a for a in scene.get('roster',[])}
        config=InteractiveConfig(**episode['config'])
        versions=([episode['config']['background_traffic_version']]
            if 'background_traffic_version' in episode['config'] else [1,2])
        for version in versions:
            base=create_interactive_env(replace(config,background_traffic_version=version,
                composed_actor_plan_path=None,
                actor_control_enabled=False if config.composed_actor_plan_path else config.actor_control_enabled),
                scenario_path=episode.get('scenario_path'))
            if {a['id'] for a in base._roster}!=old_roster.keys():continue
            roster=copy.deepcopy(base._roster)
            for actor in roster:
                flags=actor.get('conditioning',{})
                actor['conditioning']=copy.deepcopy(old_roster[actor['id']].get('conditioning',{}))
                if config.composed_actor_plan_path:
                    # Composition participant flags were added after hashing
                    # the base roster; visibility itself was already present.
                    for key in ('director_participant','entry_authorized','conditioning_eligible','conditioning_reason'):
                        if key in flags:actor['conditioning'][key]=flags[key]
                        else:actor['conditioning'].pop(key,None)
            identity=hashlib.sha256()
            identity.update(Path(base.bundle['state_path']).read_bytes())
            identity.update(base.route.tobytes())
            identity.update(json.dumps(roster,sort_keys=True).encode())
            if version>=6:identity.update(b'pedestrian_body_avoidance_v6')
            if config.road_height_version:identity.update(f'road_height_v{config.road_height_version}'.encode())
            if config.initial_speed_mps is not None:
                identity.update(json.dumps({'initial_speed_mps':float(config.initial_speed_mps)},sort_keys=True).encode())
            if config.actor_intervention_plan_path:
                identity.update(json.dumps(json.loads(Path(config.actor_intervention_plan_path).read_text()),sort_keys=True).encode())
            candidate=identity.hexdigest()
            if config.composed_actor_plan_path:
                composition=json.loads(Path(config.composed_actor_plan_path).read_text())
                candidate=hashlib.sha256((candidate+json.dumps(composition,sort_keys=True)).encode()).hexdigest()
            if candidate!=episode['scene_id']:continue
            env=create_interactive_env(replace(config,background_traffic_version=version),
                scenario_path=episode.get('scenario_path'))
            env._scene_id=candidate
            env.replay_identity_compatibility=dict(method='exact_hash_with_archived_visibility_annotations',
                annotations_source=str(scene_path.resolve()),physical_assets='current hash-verified source; unchanged')
            return env
    return None


def replay_environment(episode,*,episode_path=None):
    """Resolve the recorded asset/runtime version without executing its actions."""
    if episode.get('schema_version') != 'interactive.episode.v1':
        raise ValueError('unsupported episode schema')
    if episode_path is not None:
        base = Path(episode_path).resolve().parent
        config = dict(episode['config'])
        for name in ('initial_bundle_path', 'actor_intervention_plan_path', 'composed_actor_plan_path'):
            if config.get(name):
                config[name] = str(base / config[name])
        scenario = episode.get('scenario_path')
        episode = dict(episode, config=config, scenario_path=str(base / scenario) if scenario else None)
    env = create_interactive_env(InteractiveConfig(**episode['config']),
                            scenario_path=episode.get('scenario_path'))
    # Episodes saved before traffic initialization was versioned may use the
    # former parked-car rules. Select them only when the full scene hash matches.
    if (episode['scene_id'] != env._scene_id
            and episode['config'].get('initial_bundle_path')
            and 'background_traffic_version' not in episode['config']):
        legacy = create_interactive_env(InteractiveConfig(
            **episode['config'], background_traffic_version=1),
            scenario_path=episode.get('scenario_path'))
        if episode['scene_id'] == legacy._scene_id:
            env = legacy
    if episode['scene_id'] != env._scene_id:
        if episode['config'].get('initial_bundle_path') and 'scene_identity_version' not in episode['config']:
            versions=([episode['config']['background_traffic_version']]
                if 'background_traffic_version' in episode['config'] else [1,2])
            for version in versions:
                candidate=create_interactive_env(replace(env.config,
                    background_traffic_version=version,scene_identity_version=0),
                    scenario_path=episode.get('scenario_path'))
                if candidate._scene_id==episode['scene_id']:
                    env=candidate;break
        if episode['scene_id'] != env._scene_id and episode_path is not None:
            archived=archived_visibility_identity(episode,episode_path)
            if archived is not None:env=archived
        if episode['scene_id'] != env._scene_id:
            raise ValueError('scene assets or roster have changed')
    from closed_loop.compatibility.legacy_native_actor import legacy_actor_id, attach
    actor_id = legacy_actor_id(episode)
    if actor_id is not None:
        attach(env, actor_id)
    return env


def replay_episode(path, *, on_step=None, atol=1e-8):
    episode = json.loads(Path(path).read_text(encoding='utf-8'))
    env = replay_environment(episode,episode_path=path)
    records = episode['records']
    if not records:
        raise ValueError('episode has no initial record')

    def check(expected, index):
        actual = env.records[-1]
        for key in ('time_s', 'npc_s_m', 'npc_speed_mps'):
            if not np.allclose(actual[key], expected[key], atol=atol, rtol=0):
                raise ValueError(f'replay mismatch at record {index}: {key}')
        for key in ('npc_position_xy_m','npc_heading_xy'):
            if key in expected and not np.allclose(actual[key],expected[key],atol=atol,rtol=0):
                raise ValueError(f'replay mismatch at record {index}: {key}')
        if expected.get('actor_intervention')!=actual.get('actor_intervention'):
            raise ValueError(f'replay mismatch at record {index}: actor intervention')
        if expected.get('actor_lateral_m') is not None:
            if not np.isclose(expected['actor_lateral_m'],actual.get('actor_lateral_m'),atol=atol,rtol=0):
                raise ValueError(f'replay mismatch at record {index}: actor lateral')
        if 'actor_control' in expected:
            left=copy.deepcopy(expected['actor_control']);right=copy.deepcopy(actual.get('actor_control'))
            for item in (left,right):
                if item and item.get('action'):item['action'].pop('observation_id',None)
            # Speed ceilings were added to the diagnostic state table later.
            # Old records still verify every executed pose, velocity and action.
            if left and right:
                expected_actors={a['actor_id']:a for a in left.get('actors',[])}
                for actor in right.get('actors',[]):
                    if actor['actor_id'] in expected_actors and 'speed_ceiling_mps' not in expected_actors[actor['actor_id']]:
                        actor.pop('speed_ceiling_mps',None)
            if left!=right:raise ValueError(f'replay mismatch at record {index}: actor control')
        if expected.get('vru_control') != actual.get('vru_control'):
            raise ValueError(f'replay mismatch at record {index}: VRU control')
        if expected.get('native_actor_states')!=actual.get('native_actor_states'):
            raise ValueError(f'replay mismatch at record {index}: native Actor state')
        if expected.get('native_actor_state')!=actual.get('native_actor_state'):
            raise ValueError(f'replay mismatch at record {index}: legacy native Actor state')
        for key, value in expected['ego'].items():
            if not np.allclose(actual['ego'][key], value, atol=atol, rtol=0):
                raise ValueError(f'replay mismatch at record {index}: ego.{key}')

    check(records[0], 0)
    for index, record in enumerate(records[1:], 1):
        action = copy.deepcopy(record['action']['requested'])
        if action is not None and 'observation_id' in action:
            # IDs are session-local; replay preserves the action and rebinds
            # it to this fresh observation instead of reusing an old ID.
            action['observation_id'] = env.observation_id
        actor_action=copy.deepcopy(record.get('actor_action'))
        if actor_action:actor_action['observation_id']=env.observation_id
        observation, _, _, _, info = env.step(action,actor_action=actor_action)
        check(record, index)
        if on_step:
            on_step(env, observation, info)
    final = episode['final_info']
    for key in ('terminated', 'truncated', 'collisions'):
        if env.info()[key] != final[key]:
            raise ValueError(f'replay final outcome mismatch: {key}')
    verified={'verified': True, 'steps': len(records) - 1,
              'time_s': env.time_s, 'scene_id': env._scene_id}
    if hasattr(env,'replay_identity_compatibility'):
        verified['identity_compatibility']=env.replay_identity_compatibility
    return env,verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    args = parser.parse_args()
    _, result = replay_episode(args.episode)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
