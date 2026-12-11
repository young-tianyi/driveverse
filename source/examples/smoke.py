"""Run a single-camera identity worker and a five-camera geometry rollout on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

from closed_loop.runtime.config import ROOT, load_config
from closed_loop.simulation.environment import write_json


def build_multiview_case(directory):
    """Create a calibrated example without any downloaded driving data."""
    from PIL import Image
    from scipy.spatial.transform import Rotation
    from closed_loop.evaluation.multiview import WAYMO_VIEWS
    from closed_loop.agents.driving_agent import ConstantAgent
    from closed_loop.simulation.interactive_env import InteractiveConfig, create_interactive_env
    import numpy as np

    directory.mkdir(parents=True)
    image = directory / 'initial.png'
    Image.new('RGB', (160, 96), (30, 30, 30)).save(image)
    state = {
        'ego': {'position_xyz_m': [0., 0., 0.], 'orientation_xyzw': [0., 0., 0., 1.],
                'velocity_world_mps': [3., 0., 0.], 'speed_mps': 3.},
        'actors': [],
        'features': {'same_direction_lane_count': 1, 'ego_lane_id': 'straight'},
        'camera': {},
        'coordinate_frame': 'synthetic metric FLU',
    }
    geometry = [
        {'role': 'road_divider', 'xy_m': [[-10, y], [80, y]], 'xyz_m': [[-10, y, 0], [80, y, 0]]}
        for y in (-3.5, 3.5)
    ]
    bundle = {'dataset': 'waymo', 'source_timestamp_us': 0,
              'image': {'path': image.name, 'timestamp_us': 0}}
    for name, value in (
        ('state', state),
        ('navigation', {'positions_xyz_m': [[0, 0, 0], [40, 0, 0], [80, 0, 0]]}),
        ('map_geometry', {'geometry': geometry}),
    ):
        path = directory / f'{name}.json'
        write_json(path, value)
        bundle[f'{name}_path'] = path.name
        bundle[f'{name}_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()

    bundle_path = directory / 'bundle.json'
    write_json(bundle_path, bundle)
    core = create_interactive_env(InteractiveConfig(
        initial_bundle_path=str(bundle_path), start_s_m=0, duration_s=1.,
        dt_s=.25, physics_dt_s=1/60, observation_view=None, observation_views=()))
    core.reset()
    agent = ConstantAgent(0.)
    while not core.done:
        core.step(agent.act(core.observe()))
    episode = Path(core.save_episode(directory))
    saved = json.loads(episode.read_text(encoding='utf-8'))
    saved['config']['initial_bundle_path'] = bundle_path.name
    write_json(episode, saved)

    calibration = {}
    camera_axes = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    for view, yaw in zip(WAYMO_VIEWS, (80, 45, 0, -45, -80)):
        extrinsic = np.eye(4)
        extrinsic[:3, :3] = Rotation.from_euler('z', yaw, degrees=True).as_matrix() @ camera_axes
        extrinsic[2, 3] = 1.5
        calibration[f'CAM_{view.upper()}'] = {
            'intrin': [[100, 0, 80], [0, 100, 48], [0, 0, 1]], 'native_size': [160, 96],
            'extrin': extrinsic.tolist(), 'rgb': image.name,
        }
    profile = directory / 'camera_profile.json'
    mask = [[abs(i - j) <= 1 for j in range(len(calibration))] for i in range(len(calibration))]
    write_json(profile, {'camera_order': list(calibration), 'calibration': calibration,
                         'crossview_mask': mask})
    manifest = directory / 'case.json'
    write_json(manifest, {'id': 'synthetic_straight', 'active': True,
                          'source_episode': episode.name, 'multiview_camera_profile': profile.name})
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--multiview-only', action='store_true', help='skip the paper development smoke test')
    args = parser.parse_args(argv)
    from closed_loop.commands.evaluate import main as evaluate

    output = args.out.resolve()
    output.mkdir(parents=True)
    if not args.multiview_only:
        from closed_loop.development.pipeline import run

        config = load_config(ROOT / 'configs/closed_loop_smoke.json')
        config['output']['video'] = False
        single_view = output / 'single_view'
        single_view.mkdir()
        print(run(config, single_view))
    manifest = build_multiview_case(output / 'fixture')
    evaluate(['--case-manifest', str(manifest), '--smoke', '--out', str(output / 'multiview')])


if __name__ == '__main__':
    main()
