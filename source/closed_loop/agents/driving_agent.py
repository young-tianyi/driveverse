"""Stable upstream interface for replaceable driving agents.

The simulator never imports a model SDK. A VLM adapter, keyboard controller,
or local policy implements the same ``reset/act`` boundary.
"""
from __future__ import annotations

import base64
import copy
import importlib
import json
import time
import hashlib
from pathlib import Path
from typing import Any, Mapping, Protocol

import cv2
import numpy as np

from closed_loop.agents.driving_contract import ACTION_SCHEMA, OBSERVATION_SCHEMA, normalize_agent_action


class DrivingAgent(Protocol):
    def reset(self, metadata: Mapping[str, Any] | None = None) -> None: ...
    def act(self, observation: Mapping[str, Any]) -> Mapping[str, Any]: ...


def observation_for_agent(observation: Mapping[str, Any], *, include_image=True,
                          jpeg_quality=85) -> dict[str, Any]:
    """Detach an environment observation from NumPy/OpenCV objects."""
    result = {
        "schema_version": OBSERVATION_SCHEMA,
        "observation_id": observation.get("observation_id"),
        "episode_id": observation.get("episode_id"),
        "time_s": float(observation["time_s"]),
        "control_period_s": float(observation.get("control_period_s", .1)),
        "ego": copy.deepcopy(observation["ego"]),
        "route_remaining_m": float(observation.get("route_remaining_m", 0.)),
        "image_view": observation.get("image_view"),
        "coordinate_frames": copy.deepcopy(observation["coordinate_frames"]),
        "navigation": copy.deepcopy(observation["navigation"]),
        "camera": copy.deepcopy(observation.get("camera")),
    }
    if observation.get('observation_backend'):
        result['observation_backend'] = copy.deepcopy(observation['observation_backend'])
    if 'executed_motion_history' in observation:
        result['executed_motion_history']=copy.deepcopy(observation['executed_motion_history'])
    if observation.get('actor_control'):
        result['actor_control'] = copy.deepcopy(observation['actor_control'])
    if 'rear_traffic' in observation:
        result['rear_traffic'] = copy.deepcopy(observation['rear_traffic'])
    if 'world_scenario' in observation:
        result['world_scenario'] = copy.deepcopy(observation['world_scenario'])
    if include_image and observation.get("image") is not None:
        image = observation["image"]
        if not isinstance(image, np.ndarray):
            raise TypeError("observation.image must be a NumPy array")
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        if not ok:
            raise ValueError("could not encode observation image")
        result["image_jpeg_base64"] = base64.b64encode(encoded.tobytes()).decode("ascii")
    elif include_image and observation.get("image_jpeg_base64"):
        result["image_jpeg_base64"] = observation["image_jpeg_base64"]
    if include_image and observation.get("images"):
        result["cameras"] = copy.deepcopy(observation["cameras"])
        result["images"] = {}
        for view, image in observation["images"].items():
            if isinstance(image, Mapping) and image.get("encoding") == "jpeg_base64":
                result["images"][view] = dict(image)
                continue
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
            if not ok:
                raise ValueError(f"could not encode camera {view}")
            result["images"][view] = {"encoding": "jpeg_base64", "data": base64.b64encode(encoded.tobytes()).decode("ascii")}
    return result


class ConstantAgent:
    def __init__(self, acceleration=0.): self.acceleration = acceleration
    def reset(self, metadata=None): pass
    def act(self, observation):
        return {"schema_version": ACTION_SCHEMA, "observation_id": observation.get("observation_id"),
                "acceleration_mps2": self.acceleration, "lateral_speed_mps": 0.,
                "valid_for_s": observation["control_period_s"]}


class DemoAgent:
    def reset(self, metadata=None): pass
    def act(self, observation):
        t = float(observation["time_s"])
        acceleration = 1.5 if t < 2 else (0. if t < 4 else (-5. if t < 8 else 1.5))
        return {"schema_version": ACTION_SCHEMA, "observation_id": observation.get("observation_id"),
                "acceleration_mps2": acceleration, "lateral_speed_mps": 0.,
                "valid_for_s": observation["control_period_s"]}


class DemoKeyAgent(DemoAgent):
    """Small left/right excursions for verifying the synchronized key display."""
    def act(self, observation):
        action = super().act(observation)
        t = observation['time_s']
        action['lateral_speed_mps'] = .3 if t < 1 else (-.3 if t < 2 else 0.)
        return action


def make_agent(name: str) -> DrivingAgent:
    if name == "demo": return DemoAgent()
    if name == "demo-keys": return DemoKeyAgent()
    if name == "coast": return ConstantAgent()
    if name == "brake": return ConstantAgent(-5.)
    module, separator, factory = name.partition(":")
    if not separator or not factory: raise ValueError("agent must be demo/coast/brake or module:factory")
    agent = getattr(importlib.import_module(module), factory)()
    if not callable(getattr(agent, "act", None)) or not callable(getattr(agent, "reset", None)):
        raise ValueError("agent must implement reset(metadata) and act(observation)")
    return agent


class AgentRunner:
    """Glue that records requested/applied actions and model latency."""
    def __init__(self, env, agent, *, actor_agent=None, include_image=True, jpeg_quality=85, on_step=None, observation_dir=None):
        self.env, self.agent = env, agent
        self.actor_agent=actor_agent
        self.include_image, self.jpeg_quality = include_image, jpeg_quality
        self.receipts = []
        self.on_step = on_step
        self.observation_dir = Path(observation_dir) if observation_dir else None
        if self.observation_dir:
            self.observation_dir.mkdir(parents=True, exist_ok=True)

    def run(self, *, max_steps=None):
        self.receipts = []
        try:
            observation, info = self.env.reset()
            ego_metadata=getattr(self.env,'ego_interface_metadata',None)
            self.agent.reset(ego_metadata() if callable(ego_metadata) else self.env.interface_metadata())
            if self.actor_agent:
                from closed_loop.actors.actor_control import DIFFICULTY
                metadata=copy.deepcopy(self.env.interface_metadata())
                bound=DIFFICULTY[self.env.config.actor_control_difficulty]['merge_speed_mps']
                if self.env.config.actor_control_primitive=='pedestrian_crossing':
                    metadata['limits'].update(acceleration_mps2=[-2.,1.],lateral_speed_mps=[0.,0.])
                else:
                    metadata['limits'].update(acceleration_mps2=[-6.,3.],lateral_speed_mps=[-bound,bound])
                metadata['control_target']='non_ego_actor'
                self.actor_agent.reset(metadata)
        except Exception as exc:
            self.receipts.append({"step": 0, "status": "reset_error",
                                  "error": f"{type(exc).__name__}: {exc}"})
            raise
        steps = 0
        while not self.env.done and (max_steps is None or steps < max_steps):
            ego_view=getattr(self.env,'ego_observation',None)
            ego_input=ego_view(observation) if callable(ego_view) else observation
            public = observation_for_agent(ego_input, include_image=self.include_image, jpeg_quality=self.jpeg_quality)
            encoded = json.dumps(public, sort_keys=True, allow_nan=False).encode()
            digest = hashlib.sha256(encoded).hexdigest()
            if self.observation_dir:
                (self.observation_dir / f"{steps:06d}.json").write_bytes(encoded)
            started = time.perf_counter()
            expected_id = observation["observation_id"]
            stage = "agent"
            raw = None
            actor_raw = None
            ego_latency = actor_latency = execution_latency = 0.
            try:
                part_started=time.perf_counter()
                raw = copy.deepcopy(self.agent.act(public))
                ego_latency=time.perf_counter()-part_started
                if self.actor_agent:
                    from closed_loop.actors.actor_control import actor_observation
                    actor_public=actor_observation(self.env,
                        observation_for_agent(observation,include_image=self.include_image,jpeg_quality=self.jpeg_quality)
                        if callable(ego_view) else public)
                    if self.observation_dir:
                        actor_dir=self.observation_dir.parent/'actor_observations';actor_dir.mkdir(exist_ok=True)
                        (actor_dir/f'{steps:06d}.json').write_text(json.dumps(actor_public,sort_keys=True,allow_nan=False))
                    part_started=time.perf_counter()
                    actor_raw=copy.deepcopy(self.actor_agent.act(actor_public))
                    actor_latency=time.perf_counter()-part_started
                latency = time.perf_counter() - started
                action = normalize_agent_action(raw, expected_observation_id=expected_id,
                                            control_period_s=self.env.config.dt_s, require_envelope=True,
                                            max_accel_mps2=self.env.config.max_accel_mps2,
                                            max_brake_mps2=self.env.config.max_brake_mps2,
                                            max_lateral_speed_mps=self.env.config.max_lateral_speed_mps)
                stage = "execution"
                part_started=time.perf_counter()
                if self.actor_agent:
                    next_observation, reward, terminated, truncated, info = self.env.step(raw,actor_action=actor_raw)
                else:
                    next_observation, reward, terminated, truncated, info = self.env.step(raw)
                execution_latency=time.perf_counter()-part_started
            except Exception as exc:
                self.receipts.append({"step": steps, "observation_id": expected_id,
                                      "observation_sha256": digest, "status": stage + "_error",
                                      "inference_latency_s": latency if stage == "execution" else time.perf_counter() - started,
                                      "agent_response_repr": repr(raw),
                                      "error": f"{type(exc).__name__}: {exc}"})
                raise
            self.receipts.append({"step": steps, "observation_id": expected_id,
                                  "observation_sha256": digest, "status": "executed",
                                  "requested_action": json.loads(json.dumps(raw, allow_nan=False)),
                                  "requested_actor_action": actor_raw,
                                  "applied_actor_action": info.get('actor_action'),
                                  "applied_action": action, "execution_receipt": info["execution_receipt"],
                                  "inference_latency_s": latency,
                                  "ego_inference_latency_s":ego_latency,
                                  "actor_inference_latency_s":actor_latency,
                                  "execution_latency_s":execution_latency,
                                  "state": next_observation["ego"], "terminated": terminated, "truncated": truncated})
            if self.on_step:
                self.on_step(next_observation, info)
            execution_callback=getattr(self.agent,'record_execution',None)
            if callable(execution_callback):
                # Only own actual execution and actuator receipt cross this
                # optional boundary; no info collision/NPC/director state.
                part_started=time.perf_counter()
                execution_callback({'observation_id':next_observation['observation_id'],
                    'time_s':next_observation['time_s'],
                    'executed_motion_history':copy.deepcopy(next_observation.get('executed_motion_history',[])),
                    'ego':copy.deepcopy(next_observation['ego'])},
                    {'execution_receipt':copy.deepcopy(info['execution_receipt'])})
                self.receipts[-1]['execution_feedback_latency_s']=time.perf_counter()-part_started
            observation = next_observation
            steps += 1
        return {"info": info, "steps": steps, "receipts": self.receipts}
