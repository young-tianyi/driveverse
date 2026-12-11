"""Persistent GPU worker for causal chunk-streaming DriveForge-PAV-AR inference.

Communicates over JSON lines on stdin/stdout (protocol prefix ``@@DRIVEFORGE@@``),
keeping the DriveForge DiT, Wan2.2 VAE, optional TAEW2.2-Super streaming decoder,
and committed causal KV cache resident across closed-loop decision blocks.
"""
import argparse
import contextlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import traceback
from types import MappingProxyType

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _body_transform(body):
    tf = np.eye(4, dtype=np.float64)
    tf[:3, :3] = Rotation.from_quat(body['orientation_xyzw']).as_matrix()
    tf[:3, 3] = np.asarray(body['position_xyz_m'], dtype=np.float64)
    return tf


def _driveforge_object_type(actor):
    raw = str(actor.get('source_object_type') or actor.get('source_category') or actor.get('category') or '').lower()
    if any(k in raw for k in ('pedestrian', 'person', 'walker')):
        return 'Pedestrian'
    if any(k in raw for k in ('rider', 'cyclist', 'bicycle', 'motorcycle', 'bike')):
        return 'Cyclist'
    if any(k in raw for k in ('truck', 'bus', 'trailer', 'heavy')):
        return 'Truck'
    if any(k in raw for k in ('car', 'auto', 'vehicle', 'sedan', 'suv', 'van')):
        return 'Car'
    return 'Others'


def _extract_camera_params(camera_profile, camera_order):
    """Build DriveForge ``camera_params`` dict from DriveVerse camera profile."""
    calibration = camera_profile['calibration']
    params = {}
    for cam in camera_order:
        # Support either exact key ('front_wide') or prefixed ('CAM_FRONT_WIDE')
        entry = calibration.get(cam) or calibration.get('CAM_' + cam.upper())
        if entry is None:
            raise KeyError(f'Missing calibration for camera {cam!r}')
        if entry.get('camera_model') == 'ftheta' and 'ftheta_intrinsic' in entry:
            t_cam = entry.get('T_cam_to_ego') or entry.get('camera_to_ego') or entry.get('extrin')
            native = entry.get('image_size') or [int(entry['native_size'][1]), int(entry['native_size'][0])]
            params[cam] = dict(
                camera_model='ftheta',
                ftheta_intrinsic=list(entry['ftheta_intrinsic']),
                T_cam_to_ego=t_cam,
                image_size=list(native),
            )
        else:
            # Fallback for pinhole camera profiles
            k = np.asarray(entry['intrin'], dtype=np.float64)
            w, h = entry['native_size']
            params[cam] = dict(
                camera_model='pinhole_rectified',
                distortion_policy='dataset_undistorted_rectified',
                pinhole_intrinsic=[float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])],
                T_cam_to_ego=entry.get('T_cam_to_ego') or entry.get('extrin'),
                calibration_size=[int(h), int(w)],
                image_size=[int(h), int(w)],
            )
    return params


def _load_taehv_module(taehv_py):
    if taehv_py is None:
        import taehv  # type: ignore
        return taehv
    spec = importlib.util.spec_from_file_location('_driveforge_taehv', str(taehv_py))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class Worker:
    def __init__(self, args):
        self.args = args
        self.pipe = None
        self.supervae = None
        self.taehv_mod = None
        self.stream_decoder = None
        self.device = None
        self.cameras = None
        self.view_ids = None
        self.camera_params = None
        self.camera_conditions = None
        self.projectors = None
        self.context = None
        self.first_frame_latents = None  # list[V] of [1, 48, 1, H_lat, W_lat]
        self.kv_history = {}
        self.ws_frames = None  # list[V] of list[PIL.Image]
        self.gen_latents = None  # list[V] of list[Tensor]
        self.latent_cursor = 0
        self.ground_offset_m = None
        self.schedule = (1000.0, 750.0, 500.0, 250.0)
        self.num_frame_per_block = 3
        self.width = 832
        self.height = 480
        self.seed = int(args.seed)

    def _init_episode(self, data):
        import torch
        from driveforge import MODEL_PRESETS, load_pipeline
        from driveforge.camera_geometry import build_camera_conditions
        from driveforge.models.modules.sequence_parallel import SequenceParallelContext
        from driveforge.world_scenario.projection import CameraProjector

        preset = MODEL_PRESETS['pav_ar']
        self.cameras = list(data.get('camera_order') or preset['cameras'])
        self.view_ids = list(preset['view_ids'])
        self.width = int(data.get('width', preset['width']))
        self.height = int(data.get('height', preset['height']))
        self.num_frame_per_block = int(data.get('num_frame_per_block', preset['num_frame_per_block']))
        self.schedule = tuple(float(t) for t in preset['schedule'])
        self.device = torch.device('cuda:0')

        if self.pipe is None:
            t0 = time.monotonic()
            torch.backends.cuda.matmul.allow_tf32 = False
            self.pipe = load_pipeline(
                checkpoint_path=self.args.checkpoint,
                aux_dir=self.args.aux_dir,
                camera_keys=self.cameras,
                camera_rig_config=None,
                causal=True,
                num_frame_per_block=self.num_frame_per_block,
                device=self.device,
                attention_backend=self.args.attention_backend,
            )
            self.pipe.enable_sequence_parallel(SequenceParallelContext())
            self.pipe.dit.causal_attention = True
            self.pipe.dit.num_frame_per_block = self.num_frame_per_block
            print(f'[DriveForge-Worker] Loaded {self.args.checkpoint.name} in {time.monotonic() - t0:.1f}s', flush=True)

        if self.args.decoder == 'super' and self.supervae is None:
            if not self.args.taew22_weights:
                raise ValueError('--taew22-weights is required when --decoder=super')
            self.taehv_mod = _load_taehv_module(self.args.taehv_py)
            self.supervae = (
                self.taehv_mod.TAEHV(str(self.args.taew22_weights))
                .bfloat16()
                .to(self.device)
                .eval()
                .requires_grad_(False)
            )
            self.supervae.encoder = torch.nn.Sequential()
            print('[DriveForge-Worker] Loaded TAEW2.2-Super streaming decoder', flush=True)

        # Reset per-episode state
        self.camera_params = _extract_camera_params(data['camera_profile'], self.cameras)
        self.camera_conditions = build_camera_conditions(
            self.camera_params, self.cameras, self.height, self.width
        )
        self.projectors = {
            cam: CameraProjector(self.camera_params[cam], self.width, self.height)
            for cam in self.cameras
        }

        with torch.inference_mode():
            self.pipe.text_encoder.to(self.device)
            prompt = str(data.get('prompt', ''))
            self.context, _ = self.pipe._encode_prompts_multiview(prompt, len(self.cameras))
            self.pipe.text_encoder.to('cpu')
            torch.cuda.empty_cache()

            self.pipe.vae.to(self.device)
            self.first_frame_latents = []
            for cam in self.cameras:
                img_path = data['source_first_frames'][cam]
                with Image.open(img_path) as im:
                    pil_img = im.convert('RGB').resize((self.width, self.height), Image.Resampling.BICUBIC)
                lat = self.pipe.encode_video([pil_img], tiled=True)
                self.first_frame_latents.append(lat.detach())

        self.kv_history = {}
        self.ws_frames = [[] for _ in self.cameras]
        self.gen_latents = [[] for _ in self.cameras]
        self.latent_cursor = 0
        self.ground_offset_m = data.get('ground_offset_m')
        self.stream_decoder = self.taehv_mod.StreamingTAEHV(self.supervae) if self.supervae is not None else None

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _render_new_ws_frames(self, data, folder):
        from driveforge.world_scenario.ground_grid import build_world_ground_grid
        from driveforge.world_scenario.renderer import render_world_scenario_frame

        states = data['states']
        ego_poses = np.stack([_body_transform(s['ego']) for s in states], axis=0)
        objects_per_frame = []
        for s in states:
            frame_objs = []
            for actor in s.get('actors', ()):
                dims = actor.get('dimensions_m') or actor.get('dimensions_lwh_m') or [4.5, 1.9, 1.6]
                frame_objs.append(dict(
                    object_type=_driveforge_object_type(actor),
                    object_lwh=[float(dims[0]), float(dims[1]), float(dims[2])],
                    object_to_world=_body_transform(actor),
                ))
            objects_per_frame.append(frame_objs)

        grid_segments = None
        if data.get('enable_grid', True):
            grid_segments, grid_meta = build_world_ground_grid(
                ego_poses=ego_poses,
                map_points=None,
                objects_per_frame=objects_per_frame,
                ground_offset_m=self.ground_offset_m,
                spacing_m=float(data.get('grid_spacing_m', 10.0)),
                radius_m=float(data.get('grid_radius_m', 60.0)),
            )
            if self.ground_offset_m is None and isinstance(grid_meta, dict) and 'ground_offset_m' in grid_meta:
                self.ground_offset_m = float(grid_meta['ground_offset_m'])

        already = len(self.ws_frames[0])
        for fid in range(already, len(states)):
            for v, cam in enumerate(self.cameras):
                t_cam_to_ego = np.asarray(self.camera_params[cam]['T_cam_to_ego'], dtype=np.float64)
                cam_to_world = ego_poses[fid] @ t_cam_to_ego
                arr = render_world_scenario_frame(
                    camera_to_world=cam_to_world,
                    projector=self.projectors[cam],
                    grid_segments=grid_segments,
                    objects=objects_per_frame[fid],
                    hdmap=None,
                    grid_radius_m=float(data.get('grid_radius_m', 60.0)),
                )
                pil = Image.fromarray(arr)
                self.ws_frames[v].append(pil)
                ws_path = folder / 'ws' / cam / f'{fid:03d}.png'
                ws_path.parent.mkdir(parents=True, exist_ok=True)
                pil.save(ws_path)

    def _encode_chunk_control(self, start, end):
        import torch

        n_views = len(self.cameras)
        # Pad tail if terminal partial block isn't 4k+1 aligned
        n_pix = len(self.ws_frames[0])
        pad = (4 - (n_pix - 1) % 4) % 4
        per_view = []
        self.pipe.vae.to(self.device)
        for v in range(n_views):
            seq = self.ws_frames[v] if pad == 0 else (self.ws_frames[v] + [self.ws_frames[v][-1]] * pad)
            lat = self.pipe.encode_video(seq, tiled=True)
            per_view.append(lat[:, :, start:end])
        # Match MultiViewWanVideoCond control layout
        ws_cat = torch.cat(per_view, dim=2)
        control_keys = list(getattr(self.pipe, 'control_keys', ['world_scenario']))
        per_key = [ws_cat if k == 'world_scenario' else torch.zeros_like(ws_cat) for k in control_keys]
        if getattr(self.pipe, 'num_control_branches', 1) > 1:
            return per_key
        result = torch.cat(per_key, dim=1)
        if len(per_key) > 1:
            result = result / math.sqrt(len(per_key))
        return result

    def _denoise_chunk(self, start, end, control_latents):
        import torch

        n_views = len(self.cameras)
        chunk_lat = end - start
        ref = self.first_frame_latents[0]
        c_dim, h_lat, w_lat = ref.shape[1], ref.shape[3], ref.shape[4]
        dtype = ref.dtype

        view_sel = torch.tensor(self.view_ids, device=self.device, dtype=torch.long)
        view_indices_B_T = view_sel.view(n_views, 1).expand(n_views, chunk_lat).reshape(1, n_views * chunk_lat)
        num_cond = torch.ones(n_views, device=self.device, dtype=torch.long)

        def _pin(x):
            if start != 0:
                return x
            out = x.clone()
            for v in range(n_views):
                out[:, :, v * chunk_lat : v * chunk_lat + 1] = self.first_frame_latents[v]
            return out

        current = _pin(torch.randn((1, c_dim, n_views * chunk_lat, h_lat, w_lat), device=self.device, dtype=dtype))
        frozen = MappingProxyType(dict(self.kv_history))
        exit_step = len(self.schedule) - 1

        common = dict(
            context=self.context,
            n_views=n_views,
            view_indices_B_T_latent=view_indices_B_T,
            num_conditional_frames_per_view=num_cond,
            control_latents=control_latents,
            camera_conditions=self.camera_conditions,
            control_context_scale=1.0,
            frame_start=start,
        )

        with torch.inference_mode():
            for j, t in enumerate(self.schedule):
                ts = torch.tensor([t], device=self.device, dtype=torch.float32)
                pred = self.pipe.dit(latents=current, timestep=ts, kv_history=frozen, kv_commit=None, **common)
                x0 = _pin(current - (t / 1000.0) * pred)
                if j < exit_step:
                    sigma = self.schedule[j + 1] / 1000.0
                    current = _pin((1.0 - sigma) * x0 + sigma * torch.randn_like(x0))

            sink = {}
            self.pipe.dit(
                latents=x0,
                timestep=torch.zeros(1, device=self.device, dtype=torch.float32),
                kv_history=frozen,
                kv_commit=sink,
                **common,
            )
            self.kv_history = sink
        return x0

    def _decode_new_frames(self, x0_chunk, prev_count, new_count):
        import torch

        n_views = len(self.cameras)
        chunk_lat = x0_chunk.shape[2] // n_views
        for v in range(n_views):
            self.gen_latents[v].append(x0_chunk[:, :, v * chunk_lat : (v + 1) * chunk_lat].detach())

        if self.args.decoder == 'super' and self.stream_decoder is not None:
            # Stream only the newly generated chunk latents through TAEW2.2-Super
            z5 = (
                torch.cat([x0_chunk[:, :, v * chunk_lat : (v + 1) * chunk_lat] for v in range(n_views)], dim=0)
                .permute(0, 2, 1, 3, 4)
                .contiguous()
                .to(device=self.device, dtype=torch.bfloat16)
            )
            rgb_parts = []
            with torch.inference_mode():
                for k in range(chunk_lat):
                    y = self.stream_decoder.decode(z5[:, k : k + 1])
                    step_parts = []
                    while y is not None:
                        step_parts.append(y)
                        y = self.stream_decoder.decode()
                    if step_parts:
                        rgb_parts.append(
                            (torch.cat(step_parts, dim=1).float() * 255.0)
                            .round()
                            .clamp(0, 255)
                            .byte()
                            .permute(0, 1, 3, 4, 2)
                            .cpu()
                        )
            arr = torch.cat(rgb_parts, dim=1).numpy()  # [V, T_new_padded, H, W, 3]
            # For chunk 0, frame 0 is the first frame (already returned at t=0), so skip index 0
            offset = 1 if prev_count == 1 else 0
            per_cam = {}
            for v, cam in enumerate(self.cameras):
                per_cam[cam] = [Image.fromarray(arr[v, offset + i]) for i in range(new_count)]
            return per_cam

        # Native Wan2.2 VAE decode (highest fidelity)
        self.pipe.vae.to(self.device)
        per_cam = {}
        with torch.inference_mode():
            for v, cam in enumerate(self.cameras):
                lat_all = torch.cat(self.gen_latents[v], dim=2)
                dec = self.pipe.vae.decode(
                    lat_all, device=self.device, tiled=True, tile_size=(30, 52), tile_stride=(15, 26)
                )
                imgs = self.pipe.vae_output_to_video(dec[0])
                per_cam[cam] = imgs[prev_count : prev_count + new_count]
                del dec
        return per_cam

    def render(self, command):
        import torch
        from closed_loop.runtime.artifacts import read, write

        tick = time.monotonic()
        folder = Path(command['out'])
        data = read(command['input'])
        window = int(data['window'])
        prev_count = int(data['prev_count'])
        new_count = int(data['new_count'])

        if window == 0 or self.pipe is None:
            self._init_episode(data)

        ws_t0 = time.monotonic()
        self._render_new_ws_frames(data, folder)
        ws_s = time.monotonic() - ws_t0

        n_pix = len(self.ws_frames[0])
        total_lat = (n_pix - 1 + 3) // 4 + 1
        start = self.latent_cursor
        end = total_lat
        if end <= start:
            raise ValueError(f'Invalid latent range [{start}, {end}) for n_pix={n_pix}')

        inf_t0 = time.monotonic()
        control_latents = self._encode_chunk_control(start, end)
        x0_chunk = self._denoise_chunk(start, end, control_latents)
        self.latent_cursor = end
        torch.cuda.synchronize()
        inf_s = time.monotonic() - inf_t0

        dec_t0 = time.monotonic()
        per_cam = self._decode_new_frames(x0_chunk, prev_count, new_count)
        dec_s = time.monotonic() - dec_t0

        frames = []
        for i in range(new_count):
            fid = prev_count + i
            paths = {}
            for cam in self.cameras:
                path = folder / 'rgb' / cam / f'{fid:03d}.png'
                path.parent.mkdir(parents=True, exist_ok=True)
                per_cam[cam][i].save(path)
                paths[cam] = str(path.resolve())
            frames.append(paths)

        info = dict(
            status='completed',
            window=window,
            latent_range=[start, end],
            new_frames=new_count,
            decoder=self.args.decoder,
            ws_render_s=round(ws_s, 3),
            inference_s=round(inf_s, 3),
            decode_s=round(dec_s, 3),
            wall_s=round(time.monotonic() - tick, 3),
        )
        write(folder / 'render_status.json', info)
        print(f'[DriveForge-Worker] BLOCK {window} lat=[{start},{end}) frames={new_count} ws={ws_s:.2f}s inf={inf_s:.2f}s dec={dec_s:.2f}s', flush=True)
        return dict(status='completed', frames=frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--driveforge-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--aux-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--decoder', choices=['native', 'super'], default='native')
    parser.add_argument('--taew22-weights', type=Path, default=None)
    parser.add_argument('--taehv-py', type=Path, default=None)
    parser.add_argument('--attention-backend', type=str, default='sdpa')
    args = parser.parse_args()

    sys.path.insert(0, str(args.driveforge_root))
    import torch
    torch.set_num_threads(4)

    worker = Worker(args)
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            with contextlib.redirect_stdout(sys.stderr):
                response = worker.render(json.loads(line))
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            response = dict(status='error', error_type=type(error).__name__, message=str(error))
        print('@@DRIVEFORGE@@' + json.dumps(response), flush=True)


if __name__ == '__main__':
    main()
