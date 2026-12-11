"""Online DriveForge-PAV-AR adapter: render executed WS blocks with live KV-cache streaming.

DriveForge runs in its own Python/CUDA environment as a persistent GPU worker
process so model weights remain resident across chunks and episodes. No saved
future Ego trajectory is read by this adapter.
"""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

from benchmark_interfaces import MultiViewObservation
from closed_loop.runtime.artifacts import read, write
from closed_loop.simulation.state_sampling import sample_executed_states


PAV_VIEWS = ['front_wide', 'cross_right', 'rear_right', 'rear_left', 'cross_left']


def resize_pav_cameras(cameras, width=832, height=480):
    result = copy.deepcopy(cameras)
    for camera in result.values():
        k = np.asarray(camera['intrinsics_matrix'], dtype=float)
        k[0] *= width / camera['width_px']
        k[1] *= height / camera['height_px']
        camera.update(
            width_px=int(width),
            height_px=int(height),
            intrinsics_matrix=k.tolist(),
            intrinsics=dict(fx_px=float(k[0, 0]), fy_px=float(k[1, 1]),
                            cx_px=float(k[0, 2]), cy_px=float(k[1, 2])),
        )
    return result


class DriveForgeMultiView:
    """Causal chunk-streaming multi-camera world model backed by DriveForge-PAV-AR."""

    generated = True
    name = 'driveforge_pav_ar_online'
    block_mode = True
    camera_period_s = 0.1  # 10 Hz native DriveForge rate

    def __init__(self, settings=None):
        self.settings = dict(settings or {})
        self.process = None
        self.log = None
        self.width = int(self.settings.get('width', 832))
        self.height = int(self.settings.get('height', 480))
        self.fps = int(self.settings.get('fps', 10))
        self.camera_period_s = 1.0 / self.fps
        self.num_frame_per_block = int(self.settings.get('num_frame_per_block', 3))
        self.window = 0
        self.physics = []
        self.samples = []
        self.metadata = None
        self.directory = None
        self.base = None

    def configure_cameras(self, cameras):
        return resize_pav_cameras(cameras, width=self.width, height=self.height)

    def reset(self, metadata):
        self.close()
        self.metadata = metadata
        self.physics = []
        self.samples = []
        self.window = 0
        self.directory = Path(metadata['output_dir']) / 'driveforge'
        self.directory.mkdir(parents=True, exist_ok=True)

        bundle = metadata['initial_bundle']
        state0 = read(bundle['state_path'])
        prompt = self.settings.get('prompt') or state0.get('scene_description') or 'Clear daytime urban driving scene.'
        self.base = dict(
            schema_version='driveforge.executed_ws.v1',
            case_id=metadata.get('case_id') or metadata['episode_id'],
            candidate_id=metadata['episode_id'],
            camera_profile=metadata['camera_profile'],
            camera_order=list(metadata['camera_order']),
            fps=self.fps,
            width=self.width,
            height=self.height,
            num_frame_per_block=self.num_frame_per_block,
            prompt=prompt,
            source_first_frames=dict(metadata['source_first_frames']),
            ground_offset_m=self.settings.get('ground_offset_m'),
            enable_grid=bool(self.settings.get('enable_grid', True)),
            grid_spacing_m=float(self.settings.get('grid_spacing_m', 10.0)),
            grid_radius_m=float(self.settings.get('grid_radius_m', 60.0)),
        )

        driveforge_root = self.settings.get('driveforge_root')
        checkpoint = self.settings.get('checkpoint')
        aux_dir = self.settings.get('aux_dir')
        if not driveforge_root or not checkpoint or not aux_dir:
            raise ValueError('DriveForge requires settings.driveforge_root, settings.checkpoint, and settings.aux_dir')

        root_path = Path(driveforge_root).expanduser().resolve()
        ckpt_path = Path(checkpoint).expanduser().resolve()
        aux_path = Path(aux_dir).expanduser().resolve()
        python_path = Path(self.settings.get('python', sys.executable)).expanduser()
        for label, p in [
            ('driveforge_root', root_path),
            ('checkpoint', ckpt_path),
            ('aux_dir', aux_path),
            ('worker Python', python_path),
        ]:
            if not p.exists():
                raise FileNotFoundError(f'DriveForge {label} not found: {p}')

        gpu = str(self.settings.get('gpu', 0))
        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES=gpu,
            OMP_NUM_THREADS='4',
            TOKENIZERS_PARALLELISM='false',
        )
        if self.settings.get('kv_cache_cpu', False):
            env['DRIVEFORGE_KV_CACHE_CPU'] = '1'

        cmd = [
            str(python_path.absolute()),
            str(Path(__file__).with_name('driveforge_worker.py')),
            '--driveforge-root', str(root_path),
            '--checkpoint', str(ckpt_path),
            '--aux-dir', str(aux_path),
            '--out', str(self.directory),
            '--gpu', gpu,
            '--seed', str(int(self.settings.get('seed', 42))),
            '--decoder', str(self.settings.get('decoder', 'native')),
            '--attention-backend', str(self.settings.get('attention_backend', 'sdpa')),
        ]
        if self.settings.get('taew22_weights'):
            cmd += ['--taew22-weights', str(Path(self.settings['taew22_weights']).expanduser().resolve())]
        if self.settings.get('taehv_py'):
            cmd += ['--taehv-py', str(Path(self.settings['taehv_py']).expanduser().resolve())]

        self.log = (self.directory / 'worker.log').open('w')
        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
            env=env,
        )

    def next_control_period_s(self):
        # Wan2.2 VAE uses 4x temporal compression:
        # Chunk 0 (3 latent frames): pixel 0 (first frame) + 8 new frames -> 0.8 s at 10 Hz.
        # Subsequent chunks (3 latent frames): 12 new frames -> 1.2 s at 10 Hz.
        frames_in_block = (4 * (self.num_frame_per_block - 1)) if self.window == 0 else (4 * self.num_frame_per_block)
        return round(frames_in_block / float(self.fps), 9)

    @staticmethod
    def observation(state, paths, cameras):
        return MultiViewObservation(
            float(state['time_s']),
            {
                name: dict(
                    image_path=paths[name],
                    time_s=float(state['time_s']),
                    intrinsics=camera['intrinsics'],
                    sensor_to_ego=camera['sensor_to_ego'],
                )
                for name, camera in cameras.items()
            },
            {},
            {},
        )

    def generate_block(self, executed_states, cameras):
        for state in executed_states:
            if not self.physics or state['time_s'] > self.physics[-1]['time_s'] + 1e-9:
                self.physics.append(copy.deepcopy(state))

        if not self.samples:
            state = self.physics[0]
            paths = {}
            for name, camera in cameras.items():
                path = self.directory / f'initial_{name}.png'
                with Image.open(camera['source_image_path']) as image:
                    image.convert('RGB').resize((self.width, self.height), Image.Resampling.BICUBIC).save(path)
                paths[name] = str(path.resolve())
            self.samples = [copy.deepcopy(state)]
            return [self.observation(state, paths, cameras)]

        sampled = sample_executed_states(self.physics, self.fps)
        if self.physics[-1]['time_s'] > sampled[-1]['time_s'] + 1e-7:
            sampled.append(copy.deepcopy(self.physics[-1]))
        new = [state for state in sampled if state['time_s'] > self.samples[-1]['time_s'] + 1e-7]
        if not new:
            raise ValueError('no new executed states for DriveForge block')

        all_states = self.samples + new
        folder = self.directory / f'block_{self.window:03d}'
        folder.mkdir(parents=True, exist_ok=True)
        payload = copy.deepcopy(self.base)
        payload.update(
            window=self.window,
            states=all_states,
            new_count=len(new),
            prev_count=len(self.samples),
        )
        input_path = folder / 'executed_ws.json'
        write(input_path, payload)

        command = dict(input=str(input_path), out=str(folder))
        self.process.stdin.write(json.dumps(command) + '\n')
        self.process.stdin.flush()

        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError('DriveForge worker exited; see ' + str(self.directory / 'worker.log'))
            if line.startswith('@@DRIVEFORGE@@'):
                response = json.loads(line[len('@@DRIVEFORGE@@'):])
                break
            self.log.write(line)
            self.log.flush()

        if response['status'] != 'completed':
            detail = response.get('message', response.get('error_type', 'unknown'))
            raise RuntimeError(f'DriveForge block {self.window} failed: {detail}')

        frames = response['frames']
        if len(frames) != len(new):
            raise ValueError(f'DriveForge output count ({len(frames)}) != executed states ({len(new)})')

        self.samples.extend(new)
        self.window += 1
        return [self.observation(state, frame, cameras) for state, frame in zip(new, frames)]

    def close(self):
        if self.process:
            if self.process.poll() is None:
                try:
                    self.process.stdin.close()
                except OSError:
                    pass
                try:
                    self.process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            if self.process.stdout:
                self.process.stdout.close()
            self.process = None
        if self.log:
            self.log.close()
            self.log = None


def create_world_model(settings):
    return DriveForgeMultiView(settings)
