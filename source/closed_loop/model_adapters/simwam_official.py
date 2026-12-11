"""Action-only adapter for the official Waymo SimWAM implementation.

No model architecture is reimplemented here. The official model configuration,
factory, checkpoint loader and image transforms are used. Large auxiliary models
are never downloaded implicitly. Predictions are *open-loop* ego-local XY points.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Sequence


OFFICIAL_COMMIT = "1433ee7e06a62bd8b89da74455df0d82bda7b726"
PREDICTION_TIMES = [i / 4 for i in range(1, 21)]
NAV_COMMANDS = {"left": [1, 0, 0, 0], "straight": [0, 1, 0, 0],
                "right": [0, 0, 1, 0], "unknown": [0, 0, 0, 1]}


def _add_official_source(official_root: str | Path) -> Path:
    root = Path(official_root).expanduser().resolve()
    required = root / "src/simwam/models/wan22/simwam.py"
    if not required.is_file():
        raise FileNotFoundError(f"Official SimWAM checkout is incomplete: {required}")
    source = str(root / "src")
    if source not in sys.path:
        sys.path.insert(0, source)
    return root


@contextmanager
def _local_assets_only(aux_root: Path):
    """Temporarily force the official asset resolver to use a local directory."""
    updates = {"DIFFSYNTH_MODEL_BASE_PATH": str(aux_root),
               "DIFFSYNTH_SKIP_DOWNLOAD": "true",
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    old = {key: os.environ.get(key) for key in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _vae_shim(vae_path: str | Path, aux_root: str | Path) -> Path:
    """Link an existing VAE into our private resolver tree; never alter its source."""
    vae = Path(vae_path).expanduser().resolve(strict=True)
    if not vae.is_file() or vae.stat().st_size == 0:
        raise ValueError(f"Invalid local VAE: {vae}")
    aux = Path(aux_root).expanduser().absolute()
    target = aux / "Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        if target.resolve() != vae:
            raise FileExistsError(f"Refusing to replace an existing auxiliary VAE: {target}")
    else:
        target.symlink_to(vae)
    return aux


def _finite_vector(values: Sequence[float], length: int, name: str) -> list[float]:
    result = [float(value) for value in values]
    if len(result) != length or not all(math.isfinite(value) for value in result):
        raise ValueError(f"{name} must contain {length} finite values")
    return result


def load_fixed_context(cache_path: str | Path):
    """Match WaymoVideoDataset._get_cached_text_context, including its mask rule."""
    import torch

    path = Path(cache_path).expanduser().resolve(strict=True)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    context, mask = payload["context"], payload["mask"].bool()
    if tuple(context.shape) != (256, 4096) or tuple(mask.shape) != (256,):
        raise ValueError("Official Waymo context must be [256,4096] with mask [256]")
    if not torch.isfinite(context).all() or not mask.any():
        raise ValueError("Prompt cache has invalid context or an empty token mask")
    context = context.to(torch.bfloat16).clone()
    context[~mask] = 0
    return context.contiguous(), torch.ones_like(mask).contiguous()


class SimWAMWaymoAdapter:
    """Load the model once, then infer many observations or switch IL/RL weights.

    Image preprocessing intentionally stretches to W=480,H=512, matching the
    official Waymo dataset; it does not crop, letterbox or use BGR. Caller supplies
    current ego-frame [vx,vy,ax,ay] in m/s and m/s^2 and route-only navigation.
    """

    def __init__(self, *, official_root: str | Path, checkpoint_path: str | Path,
                 stats_path: str | Path, context_cache_path: str | Path,
                 vae_path: str | Path, aux_root: str | Path,
                 device: str = "cpu", dtype: str = "bfloat16", cpu_threads: int = 4):
        import torch
        from omegaconf import OmegaConf

        self.official_root = _add_official_source(official_root)
        # Direct official factory avoids runtime.py's unrelated trainer imports.
        from simwam.models.wan22.simwam import SimWAM

        if dtype not in {"bfloat16", "float32", "float16"}:
            raise ValueError("dtype must be bfloat16, float32 or float16")
        self.device, self.dtype_name = str(device), dtype
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; choose device=cpu explicitly")
        if self.device == "cpu":
            torch.set_num_threads(max(1, int(cpu_threads)))
        self.torch_dtype = getattr(torch, dtype)
        self.context_path = Path(context_cache_path).expanduser().resolve(strict=True)
        self.context, self.context_mask = load_fixed_context(self.context_path)
        self.stats_path = Path(stats_path).expanduser().resolve(strict=True)
        stats = json.loads(self.stats_path.read_text(encoding="utf-8"))["future_traj_4hz"]
        low = _finite_vector([stats[axis]["q1"] for axis in ("x", "y")], 2, "q1")
        high = _finite_vector([stats[axis]["q99"] for axis in ("x", "y")], 2, "q99")
        if any(upper <= lower for lower, upper in zip(low, high)):
            raise ValueError("Training q99 must be greater than q1 for both axes")
        self.norm_low = torch.tensor(low, dtype=torch.float32)
        self.norm_span = torch.tensor(high, dtype=torch.float32) - self.norm_low
        config_path = self.official_root / "configs/model/simwam_navsim.yaml"
        config = OmegaConf.load(config_path)
        # Apply only overrides from the official Waymo task and inference config.
        config.proprio_dim = 8
        config.mot_checkpoint_mixed_attn = False
        config.mot_attention_mask_mode = "isolated"
        config.video_dit_config.action_dim = 2
        config.action_dit_config.action_dim = 2
        config.video_dit_config.use_gradient_checkpointing = False
        config.action_dit_config.use_gradient_checkpointing = False
        video_config = OmegaConf.to_container(config.video_dit_config, resolve=True)
        action_config = OmegaConf.to_container(config.action_dit_config, resolve=True)
        video_scheduler = OmegaConf.to_container(config.video_scheduler, resolve=True)
        action_scheduler = OmegaConf.to_container(config.action_scheduler, resolve=True)
        self.config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
        aux = _vae_shim(vae_path, aux_root)
        # The factory initializes DiTs, then full trained weights overwrite them.
        # Text encoder is omitted because an authentic fixed-prompt cache is used.
        started = time.perf_counter()
        print(json.dumps({"stage": "official_model_construct", "device": self.device,
                          "dtype": self.dtype_name}), flush=True)
        with _local_assets_only(aux):
            self.model = SimWAM.from_wan22_pretrained(
                device=self.device, torch_dtype=self.torch_dtype,
                model_id=str(config.model_id), tokenizer_model_id=str(config.tokenizer_model_id),
                tokenizer_max_len=256, load_text_encoder=False, proprio_dim=8,
                redirect_common_files=False, video_dit_config=video_config,
                action_dit_config=action_config, action_dit_pretrained_path=None,
                skip_dit_load_from_pretrain=True, mot_checkpoint_mixed_attn=False,
                mot_attention_mask_mode="isolated",
                video_train_shift=float(video_scheduler["train_shift"]),
                video_infer_shift=float(video_scheduler["infer_shift"]),
                video_num_train_timesteps=int(video_scheduler["num_train_timesteps"]),
                action_train_shift=float(action_scheduler["train_shift"]),
                action_infer_shift=float(action_scheduler["infer_shift"]),
                action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
                action_prediction_type=str(action_scheduler.get("prediction_type", "velocity")),
                action_sigma_clamp_min=float(action_scheduler.get("sigma_clamp_min", 0.1)),
            )
        self.initialization_seconds = time.perf_counter() - started
        print(json.dumps({"stage": "official_model_constructed",
                          "seconds": self.initialization_seconds}), flush=True)
        self.load_checkpoint(checkpoint_path)

    def load_checkpoint(self, checkpoint_path: str | Path) -> dict:
        """Strictly replace both experts and proprio encoder; retain the same VAE."""
        from simwam.datasets.waymo.checkpoint import load_waymo_checkpoint

        started = time.perf_counter()
        info = load_waymo_checkpoint(self.model, checkpoint_path)
        self.model.eval()
        self.checkpoint_info = info
        print(json.dumps({"stage": "official_checkpoint_loaded", "checkpoint": str(checkpoint_path),
                          "seconds": time.perf_counter() - started}), flush=True)
        return dict(info)

    def infer(self, image_path: str | Path, ego_state4: Sequence[float],
              nav4: Sequence[float], *, seed: int = 42, num_steps: int = 10) -> dict:
        import torch
        from PIL import Image
        import torchvision.transforms.functional as transforms_F

        ego = _finite_vector(ego_state4, 4, "ego_state4")
        nav = _finite_vector(nav4, 4, "nav4")
        if any(value not in {0.0, 1.0} for value in nav) or sum(nav) != 1:
            raise ValueError("nav4 must be one-hot [left,straight,right,unknown]")
        if int(num_steps) <= 0:
            raise ValueError("num_steps must be positive")
        path = Path(image_path).expanduser().resolve(strict=True)
        with Image.open(path) as image:
            image.load()
            original_size = list(image.size)
            image = image.convert("RGB").resize((480, 512), Image.Resampling.BILINEAR)
            tensor = transforms_F.normalize(transforms_F.to_tensor(image),
                                            mean=[0.5] * 3, std=[0.5] * 3)
        proprio = torch.tensor(ego + nav, dtype=torch.float32)
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        print(json.dumps({"stage": "infer_action_started", "steps": int(num_steps),
                          "device": self.device}), flush=True)
        with torch.inference_mode():
            action = self.model.infer_action(
                prompt=None, input_image=tensor, action_horizon=20, proprio=proprio,
                context=self.context, context_mask=self.context_mask,
                num_inference_steps=int(num_steps), seed=int(seed), tiled=False,
            )["action"].detach().cpu().float()
        if tuple(action.shape) != (20, 2) or not torch.isfinite(action).all():
            raise ValueError(f"Invalid normalized policy output: shape={tuple(action.shape)}")
        trajectory = (action + 1) * self.norm_span / 2 + self.norm_low
        if not torch.isfinite(trajectory).all():
            raise ValueError("Nonfinite denormalized policy trajectory")
        gpu_memory = None
        if self.device.startswith("cuda"):
            gpu_memory = {
                "allocated_bytes": torch.cuda.memory_allocated(self.device),
                "reserved_bytes": torch.cuda.memory_reserved(self.device),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
            }
        return {
            "predicted_trajectory": trajectory.tolist(),
            "input_metadata": {
                "image_path": str(path), "original_size_wh": original_size,
                "input_size_wh": [480, 512], "color_format": "RGB",
                "preprocessing": "PIL bilinear resize; torchvision to_tensor; mean/std=0.5",
                "ego_state": ego, "nav_command_onehot": nav,
                "nav_order": ["left", "straight", "right", "unknown"],
                "ego_state_source_requirement": "current numeric/extracted ego state, not RGB estimate",
                "coordinate_frame": "ego_at_prediction_timestamp_x_forward_y_left",
                "prediction_times_seconds": PREDICTION_TIMES,
                "prediction_representation": "absolute local XY positions in meters, not deltas",
                "normalization_stats": str(self.stats_path),
                "context_cache": str(self.context_path),
                "official_model_config_sha256": self.config_sha256,
                "official_source_commit": OFFICIAL_COMMIT,
                "checkpoint": dict(self.checkpoint_info), "dtype": self.dtype_name,
                "device": self.device, "num_inference_steps": int(num_steps),
                "gpu_memory": gpu_memory,
                "seed": int(seed), "inference_seconds": time.perf_counter() - started,
                "eval_mode": "open_loop_action_only",
                "rl_split_warning": "Official Waymo RL trained on scored validation rows; verify source overlap",
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--stats", required=True)
    parser.add_argument("--context-cache", required=True)
    parser.add_argument("--vae", required=True)
    parser.add_argument("--aux-root", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32", "float16"])
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--image", required=True)
    parser.add_argument("--ego-state", type=float, nargs=4, required=True)
    parser.add_argument("--navigation", choices=list(NAV_COMMANDS), default="unknown")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    adapter = SimWAMWaymoAdapter(
        official_root=args.official_root, checkpoint_path=args.checkpoint,
        stats_path=args.stats, context_cache_path=args.context_cache,
        vae_path=args.vae, aux_root=args.aux_root, device=args.device,
        dtype=args.dtype, cpu_threads=args.cpu_threads,
    )
    result = adapter.infer(args.image, args.ego_state, NAV_COMMANDS[args.navigation],
                           seed=args.seed, num_steps=args.num_steps)
    output = Path(args.output).expanduser().absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing prediction: {output}")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "output": str(output), "trajectory_shape": [20, 2]}))


if __name__ == "__main__":
    main()
