"""Causal, event-free driving runtime using the existing map and basic flow.

Only initialization is borrowed from the offline simulator. All subsequent
ego and NPC states are integrated online. Route tracking is automatic; the
external controller owns acceleration and optional lane-relative lateral
velocity. This is intentionally not a free-steering vehicle simulator.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from closed_loop.agents.driving_contract import ACTION_SCHEMA, INTERFACE_SCHEMA, OBSERVATION_SCHEMA, normalize_agent_action

from closed_loop.simulation.global_base_pipeline import (
    CAMERAS, _obb_overlap, camera_frame, ego_pose, front_vehicle_speed_policy,
    load_sample, route_pose, simulate, topdown_frame,
)


@dataclass(frozen=True)
class InteractiveConfig:
    initial_bundle_path: str | None = None
    background_traffic_version: int = 2
    scene_identity_version: int = 1
    road_height_version: int = 0
    composed_actor_plan_path: str | None = None
    actor_intervention_plan_path: str | None = None
    actor_control_enabled: bool = False
    actor_control_difficulty: str = 'medium'
    actor_control_inject_if_missing: bool = True
    actor_control_actor_id: str | None = None
    actor_control_primitive: str = 'right_cutin'
    actor_control_front_range_m: tuple[float, float] = (5., 15.)
    actor_control_response_reference: dict | None = None
    actor_control_lateral_bounds_m: tuple[float, float] | None = None
    ego_lateral_bounds_m: tuple[float, float] | None = None
    ego_motion_model: str = 'legacy'
    benchmark_continue_after_collision: bool = False
    benchmark_ego_collision_only: bool = False
    rear_traffic_context_enabled: bool = False
    rear_traffic_actor_id: str | None = None
    vru_actor_ids: tuple[str, ...] = ()
    sample_id: str = "na_new_york"
    traffic_profile: str = "urban_moderate"
    seed: int = 17
    start_s_m: float = 160.0
    initial_speed_mps: float | None = None
    duration_s: float = 120.0
    dt_s: float = 0.1
    physics_dt_s: float = 0.025
    max_speed_mps: float = 18.0
    max_accel_mps2: float = 4.0
    max_brake_mps2: float = 8.0
    max_lateral_speed_mps: float = 1.2
    observation_view: str | None = "front_wide"
    observation_views: tuple[str, ...] = ()

    def __post_init__(self):
        if self.road_height_version not in (0, 1):
            raise ValueError('unsupported road height version')
        if self.background_traffic_version not in (1, 2, 3, 4, 5, 6, 7):
            raise ValueError('unsupported background traffic version')
        if self.ego_motion_model not in ('legacy', 'smooth_v3'):
            raise ValueError('unsupported ego motion model')
        if not isinstance(self.rear_traffic_context_enabled, bool):
            raise ValueError('rear_traffic_context_enabled must be boolean')
        if self.rear_traffic_actor_id is not None and (not isinstance(self.rear_traffic_actor_id, str) or not self.rear_traffic_actor_id):
            raise ValueError('rear_traffic_actor_id must be a nonempty actor ID')
        if self.composed_actor_plan_path and (not self.initial_bundle_path or not self.actor_control_enabled or self.actor_intervention_plan_path):
            raise ValueError('composed actors require a recorded bundle, online actor control and no fixed intervention')
        if (not isinstance(self.vru_actor_ids, (list, tuple)) or len(self.vru_actor_ids) > 3
                or any(not isinstance(v, str) or not v for v in self.vru_actor_ids)
                or len(set(self.vru_actor_ids)) != len(self.vru_actor_ids)):
            raise ValueError('vru_actor_ids must contain up to three unique existing actor IDs')
        if self.vru_actor_ids and not self.initial_bundle_path:
            raise ValueError('VRU control requires a recorded initial bundle')
        if self.traffic_profile not in ('urban_sparse', 'urban_moderate', 'urban_dense'):
            raise ValueError('unknown traffic_profile')
        for name in ("duration_s", "dt_s", "physics_dt_s", "max_speed_mps", "max_accel_mps2", "max_brake_mps2", "max_lateral_speed_mps"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not math.isfinite(self.start_s_m) or self.start_s_m < 0:
            raise ValueError("start_s_m must be nonnegative and finite")
        if self.initial_speed_mps is not None and (not math.isfinite(self.initial_speed_mps) or not 0 <= self.initial_speed_mps <= self.max_speed_mps):
            raise ValueError('initial_speed_mps must be within speed limits')
        if self.physics_dt_s > self.dt_s:
            raise ValueError("physics_dt_s cannot exceed dt_s")
        if self.actor_intervention_plan_path and not self.initial_bundle_path:
            raise ValueError('actor interventions currently require a recorded initial bundle')
        if self.actor_control_enabled and not self.initial_bundle_path:
            raise ValueError('actor control currently requires a recorded initial bundle')
        if self.actor_control_enabled and self.actor_intervention_plan_path:
            raise ValueError('online actor control and fixed actor plan are mutually exclusive')
        if (not isinstance(self.actor_control_enabled,bool) or not isinstance(self.actor_control_inject_if_missing,bool)
                or not isinstance(self.benchmark_continue_after_collision,bool)
                or not isinstance(self.benchmark_ego_collision_only,bool)):
            raise ValueError('actor control flags must be boolean')
        if self.actor_control_difficulty not in ('easy','medium','hard'):
            raise ValueError('actor_control_difficulty must be easy, medium, or hard')
        if self.actor_control_primitive not in ('right_cutin', 'left_cutin', 'lead_vehicle_hard_brake', 'pedestrian_crossing'):
            raise ValueError('unsupported online actor primitive')
        low, high = self.actor_control_front_range_m
        if not all(math.isfinite(v) for v in (low, high)) or not 0 < low <= high:
            raise ValueError('actor front range must be positive and ordered')
        if self.actor_control_lateral_bounds_m is not None:
            low, high = self.actor_control_lateral_bounds_m
            if not all(math.isfinite(v) for v in (low, high)) or low >= high:
                raise ValueError('actor lateral bounds must be finite and ordered')
        if self.ego_lateral_bounds_m is not None:
            low, high = self.ego_lateral_bounds_m
            if (not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (low, high))
                    or not all(math.isfinite(v) for v in (low, high)) or low >= high):
                raise ValueError('ego lateral bounds must be finite and ordered')
        if self.actor_control_response_reference is not None:
            reference = self.actor_control_response_reference
            if not isinstance(reference, dict) or set(reference) != {'reaction_s', 'braking_mps2', 'clearance_reserve_m'}:
                raise ValueError('response reference requires reaction_s, braking_mps2, clearance_reserve_m')
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in reference.values()) or reference['braking_mps2'] <= 0:
                raise ValueError('invalid response reference')
        if self.observation_view not in (None, "topdown", *CAMERAS):
            raise ValueError("unknown observation_view")
        if any(view not in CAMERAS for view in self.observation_views):
            raise ValueError("observation_views must contain supported cameras")


class InteractiveEgoEnv:
    """reset/step contract shared by manual controls and driving agents.

    ``acceleration_mps2`` controls longitudinal acceleration; zero coasts.
    ``lateral_speed_mps`` moves left (+) or right (-) relative to the route.
    Route bends are followed automatically. Traffic reads the current ego
    state, but never projects, caps, brakes, or rewrites the ego trajectory.
    """

    def __init__(self, config: InteractiveConfig | None = None, *, scenario_path=None):
        self.config = config or InteractiveConfig()
        self.scenario_path = str(Path(scenario_path).resolve()) if scenario_path else None
        self._observation_revision = 0
        self._load_scene()
        self.reset()

    def _load_scene(self):
        _, data, self.roads = load_sample(self.config.sample_id, scenario_path=self.scenario_path)
        self.route, self.route_s = data["route"], data["route_s"]
        if self.config.start_s_m >= self.route_s[-1] - 1:
            raise ValueError("start_s_m must be inside the route")
        meta = copy.deepcopy(data["route_meta"])
        meta.pop("solver_numeric_execution", None)
        # The short bootstrap supplies roster, appearance, lane offsets and
        # controller parameters only. Its precomputed future is never used.
        baseline = simulate(self.route, self.route_s, meta, seed=self.config.seed,
                            traffic_profile=self.config.traffic_profile,
                            segment_start_s=self.config.start_s_m, duration_s=1.,
                            events=[], special_events=[], roads=self.roads)
        self._roster = copy.deepcopy(baseline["vehicles"])
        self._initial_speed = min(self.config.max_speed_mps, float(baseline["ego_speed"]))
        if self.config.initial_speed_mps is not None:
            self._initial_speed = float(self.config.initial_speed_mps)
        self._initial_lateral = float(baseline["ego_lane_offset"])
        self._render_meta = {k: copy.deepcopy(baseline[k]) for k in
                             ("lane_count", "one_way", "road_profile", "ego_lane_id")}
        self._camera_metadata = {
            view: {"view": view, "encoding": "jpeg_base64", "color_space": "RGB after decoding",
                   "width_px": 960, "height_px": 540, "yaw_left_deg": yaw,
                   "height_m": 1.6, "intrinsics": {"fx_px": 528., "fy_px": 459., "cx_px": 480., "cy_px": 232.2},
                   "renderer": "synthetic_ground_projection.v1"}
            for view, yaw in CAMERAS.items()
        }
        identity = hashlib.sha256()
        identity.update(self.route.tobytes())
        identity.update(json.dumps(self._roster, sort_keys=True).encode())
        self._scene_id = identity.hexdigest()

    def reset(self, *, seed=None):
        if seed is not None and int(seed) != self.config.seed:
            self.config = replace(self.config, seed=int(seed))
            self._load_scene()
        self._episode_index = getattr(self, "_episode_index", 0) + 1
        self._observation_revision += 1
        self.time_s = 0.
        self.ego_s = float(self.config.start_s_m)
        self.ego_speed = self._initial_speed
        self.ego_lateral = self._initial_lateral
        self.ego_position, self.ego_heading = ego_pose(self.route, self.route_s, self.ego_s, self.ego_lateral)
        self._ego_motion = None
        self.npc_s = np.array([v["s0"] for v in self._roster], float)
        self.npc_speed = np.array([v["speed"] for v in self._roster], float)
        self.actor_index = getattr(self, 'actor_index', None)
        self.actor_lateral = (float(self._roster[self.actor_index]['offset'])
                              if self.actor_index is not None else None)
        self.actor_lateral_speed = 0.
        self.terminated = self.truncated = False
        self.collisions = []
        self.last_action = {"acceleration_mps2": 0., "lateral_speed_mps": 0.}
        self.last_actor_action = None
        self.records = []
        self._last_receipt = None
        self._record(None)
        return self.observe(), self.info()

    @property
    def ego_state(self):
        return {"route_s_m": float(self.ego_s), "speed_mps": float(self.ego_speed),
                "lateral_offset_m": float(self.ego_lateral),
                "position_xy_m": self.ego_position.tolist(),
                "heading_xy": self.ego_heading.tolist(),
                **({'steering_angle_rad':float(self._ego_motion['steering_rad']) if self._ego_motion else 0.}
                   if self.config.ego_motion_model == 'smooth_v3' else {})}

    def _advance_ego(self, applied, distance, dt):
        from closed_loop.simulation.motion_smoothing import advance_ego
        if self._ego_motion is None:
            # Recorded runtimes restore the measured t0 pose after base reset.
            # Initialize here so their exact position and heading are retained.
            self._ego_motion = {'position_xy':self.ego_position.tolist(),
                'heading_xy':self.ego_heading.tolist(), 'steering_rad':0., 'lateral_speed':0.,
                'lateral':self.ego_lateral, 'target_lateral':self.ego_lateral,
                'vehicle':{'s0':self.ego_s, 'offset':self.ego_lateral, 'direction':1.,
                    'initial_xyz_m':[*self.ego_position.tolist(),0.], 'appearance':{'length_m':4.6}}}
        self.ego_s += advance_ego(self._ego_motion, applied, self.ego_speed, distance, dt,
            self.route, self.route_s, self.ego_s, self.config.ego_lateral_bounds_m,
            self.config.max_lateral_speed_mps)
        self.ego_position = np.array(self._ego_motion['position_xy'])
        self.ego_heading = np.array(self._ego_motion['heading_xy'])
        self.ego_lateral = self._ego_motion['lateral']

    @property
    def done(self):
        return self.terminated or self.truncated

    def normalize_action(self, action):
        return normalize_agent_action(action, expected_observation_id=self.observation_id,
                                      control_period_s=self.config.dt_s,
                                      max_accel_mps2=self.config.max_accel_mps2,
                                      max_brake_mps2=self.config.max_brake_mps2,
                                      max_lateral_speed_mps=self.config.max_lateral_speed_mps)

    def normalize_actor_action(self, action):
        if not self.config.actor_control_enabled:
            if action is not None:raise ValueError('actor control is disabled')
            return None
        if not isinstance(action,Mapping):raise ValueError('actor control requires an actor action every step')
        if action.get('schema_version')!='actor.action.v1' or action.get('actor_id')!=self._roster[self.actor_index]['id']:
            raise ValueError('actor action must bind the selected NPC id, never ego')
        from closed_loop.actors.actor_control import DIFFICULTY
        converted=dict(action);converted.pop('actor_id');converted['schema_version']=ACTION_SCHEMA
        pedestrian=(self.config.actor_control_primitive=='pedestrian_crossing')
        result=normalize_agent_action(converted, expected_observation_id=self.observation_id,
                                      control_period_s=self.config.dt_s,
                                      max_accel_mps2=1.0 if pedestrian else 3.0,
                                      max_brake_mps2=2.0 if pedestrian else 6.0,
                                      max_lateral_speed_mps=0.0 if pedestrian else DIFFICULTY[self.config.actor_control_difficulty]['merge_speed_mps'],
                                      require_envelope=True)
        return {**result,'schema_version':'actor.action.v1','actor_id':action['actor_id']}

    @property
    def episode_id(self):
        return f"{self._scene_id[:16]}-{self._episode_index}"

    @property
    def observation_id(self):
        return f"{self.episode_id}-{self._observation_revision:08d}"

    def interface_metadata(self):
        return {"schema_version": INTERFACE_SCHEMA, "episode_id": self.episode_id,
                "observation_schema": OBSERVATION_SCHEMA, "action_schema": ACTION_SCHEMA,
                "control_period_s": self.config.dt_s, "physics_period_s": self.config.physics_dt_s,
                "clock": "simulation pauses while agent computes; one action advances one control period",
                "action_semantics": {"acceleration_mps2": "positive accelerates, negative brakes; zero coasts",
                                     "lateral_speed_mps": "positive left, negative right relative to route; zero holds lane offset"},
                "limits": {"acceleration_mps2": [-self.config.max_brake_mps2, self.config.max_accel_mps2],
                           "lateral_speed_mps": [-self.config.max_lateral_speed_mps, self.config.max_lateral_speed_mps],
                           "speed_mps": [0., self.config.max_speed_mps],
                           **({'lateral_offset_m': list(self.config.ego_lateral_bounds_m)}
                              if self.config.ego_lateral_bounds_m is not None else {})},
                "route_tracking": ("automatic route following with continuous bicycle steering; lateral speed is an intent, "
                    "heading recovers while moving and stays fixed when stopped"
                    if self.config.ego_motion_model == 'smooth_v3' else
                    "automatic route following with bounded route-relative lateral offset; no free steering/trajectory tracking in v1"),
                "coordinate_frames": self._coordinate_frames(), "cameras": copy.deepcopy(self._camera_metadata),
                "environment": {"sample_id": self.config.sample_id, "scene_id": self._scene_id,
                                "seed": self.config.seed, "start_s_m": self.config.start_s_m,
                                "emergency_events_enabled": False,
                                "ego_lateral_bounds_m": (list(self.config.ego_lateral_bounds_m)
                                                          if self.config.ego_lateral_bounds_m is not None else None)}}

    @staticmethod
    def _coordinate_frames():
        return {"world": "local metric map coordinates, x east, y north",
                "route": "s increases along reference route, lateral positive to its left",
                "ego": "navigation points use x forward, y left, meters",
                "image": "pixels: x right, y down; JPEG decoded in RGB"}

    def _navigation(self):
        target_lateral = self._initial_lateral
        points = []
        left = np.array([-self.ego_heading[1], self.ego_heading[0]])
        for distance in (5., 10., 20., 30., 50.):
            station = min(float(self.route_s[-1]), self.ego_s + distance)
            position, _ = ego_pose(self.route, self.route_s, station, target_lateral)
            delta = position - self.ego_position
            points.append([float(delta @ self.ego_heading), float(delta @ left)])
        return {"reference_path_ego_xy_m": points, "preferred_lateral_offset_m": target_lateral,
                "route_remaining_m": max(0., float(self.route_s[-1]) - self.ego_s)}

    @staticmethod
    def _integrate_speed(speed, acceleration, dt, maximum):
        """Exact distance under constant acceleration, including stop/saturation."""
        if acceleration == 0:
            return speed, speed * dt
        end = float(np.clip(speed + acceleration * dt, 0., maximum))
        limit = 0. if acceleration < 0 else maximum
        transition = max(0., min(dt, (limit - speed) / acceleration))
        if 0 <= speed + acceleration * dt <= maximum:
            transition = dt
        distance = speed * transition + .5 * acceleration * transition ** 2 + end * (dt - transition)
        return end, max(0., distance)

    def _npc_accelerations(self, actor_action=None):
        # Every controller reads the same state before any actor is advanced.
        result = np.zeros(len(self._roster))
        for i, vehicle in enumerate(self._roster):
            direction = vehicle["direction"]
            leaders = []
            for j, other in enumerate(self._roster):
                gap = direction * (self.npc_s[j] - self.npc_s[i])
                if i != j and other["lane"] == vehicle["lane"] and gap > 0:
                    leaders.append((float(gap), float(self.npc_speed[j])))
            if direction == 1 and abs(vehicle["offset"] - self.ego_lateral) < 2.4:
                gap = self.ego_s - self.npc_s[i]
                if gap > 0:
                    leaders.append((float(gap), self.ego_speed))
            gap, speed = min(leaders) if leaders else (None, None)
            variation = 1 + vehicle.get("speed_variation", 0.) * math.sin(
                2 * math.pi * self.time_s / vehicle.get("speed_period_s", 8.) + vehicle.get("speed_phase", 0.))
            policy = front_vehicle_speed_policy(self.npc_speed[i], vehicle["desired_speed"] * variation, gap, speed)
            # NPCs may stop. No minimum-speed clamp or position projection.
            result[i] = float(np.clip((policy["target_speed_mps"] - self.npc_speed[i]) * 1.5,
                                      -6., vehicle.get("accel_limit_mps2", 1.2)))
        if actor_action is not None and self.actor_index is not None:
            result[self.actor_index] = float(actor_action['acceleration_mps2'])
        return result

    def _npc_poses(self):
        positions = np.full((len(self._roster), 2), np.nan)
        headings = positions.copy()
        for i, vehicle in enumerate(self._roster):
            # Actors outside the sampled route stay hidden, rather than being
            # clipped onto the endpoint and creating false collisions.
            if 0. <= self.npc_s[i] <= self.route_s[-1]:
                p, tangent = route_pose(self.route, self.route_s, self.npc_s[i])
                positions[i] = p + vehicle["offset"] * np.array([-tangent[1], tangent[0]])
                headings[i] = tangent * vehicle["direction"]
        if self.actor_index is not None and self.actor_lateral is not None and np.isfinite(positions[self.actor_index]).all():
            i=self.actor_index
            p,tangent=route_pose(self.route,self.route_s,self.npc_s[i])
            positions[i]=p+self.actor_lateral*np.array([-tangent[1],tangent[0]])
            headings[i]=tangent*self._roster[i]['direction']
        return positions, headings

    def _detect_contact(self, old_ego, old_heading, old_npc, old_heads, dt):
        positions, headings = self._npc_poses()
        for i, vehicle in enumerate(self._roster):
            if not np.isfinite(positions[i]).all():
                continue
            appearance = vehicle.get("appearance", {})
            for alpha in (.25, .5, .75, 1.):
                if np.isfinite(old_npc[i]).all():
                    p = old_npc[i] * (1 - alpha) + positions[i] * alpha
                    h = old_heads[i] * (1 - alpha) + headings[i] * alpha
                else:
                    if alpha < 1:
                        continue
                    p, h = positions[i], headings[i]
                ego = old_ego * (1 - alpha) + self.ego_position * alpha
                if np.linalg.norm(p - ego) > 12.:
                    continue
                heading = old_heading * (1 - alpha) + self.ego_heading * alpha
                if _obb_overlap(ego, heading, 4.6, 1.9, p, h,
                                appearance.get("length_m", 4.6), appearance.get("width_m", 1.9)):
                    self.collisions.append({"actor_id": vehicle["id"], "time_s": self.time_s - dt + alpha * dt})
                    if not self.config.benchmark_continue_after_collision:
                        self.terminated = True
                    return

    def _advance_npcs(self, accelerations, dt):
        for i, vehicle in enumerate(self._roster):
            speed_cap = vehicle.get('speed_ceiling_mps',
                max(14., vehicle['speed'], vehicle['desired_speed']))
            self.npc_speed[i], distance = self._integrate_speed(self.npc_speed[i], accelerations[i], dt,
                speed_cap)
            self.npc_s[i] += vehicle['direction'] * distance

    def step(self, action=None, *, actor_action=None, on_physics_step=None):
        if self.done:
            raise RuntimeError("episode finished; reset before stepping")
        requested = dict(action) if isinstance(action, Mapping) else action
        applied = self.normalize_action({} if action is None else action)
        actor_applied = self.normalize_actor_action(actor_action)
        self.last_action = applied
        self.last_actor_action = actor_applied
        before_time, before_lateral = self.time_s, self.ego_lateral
        self._last_receipt = {"requested_action": copy.deepcopy(action or {}),
                              "applied_action": copy.deepcopy(applied),
                              "clipped": any(float(action.get(k, 0.)) != float(applied[k])
                                             for k in ("acceleration_mps2", "lateral_speed_mps")
                                             if isinstance(action, Mapping) and k in action),
                              "control_period_s": self.config.dt_s}
        before_actor_lateral=self.actor_lateral
        if actor_applied:
            self._last_receipt['actor_execution']={'requested_action':copy.deepcopy(actor_action),
                'applied_action':copy.deepcopy(actor_applied),
                'clipped':any(float(actor_action[k])!=float(actor_applied[k])
                    for k in ('acceleration_mps2','lateral_speed_mps'))}
        remaining = min(self.config.dt_s, self.config.duration_s - self.time_s)
        execution_duration = remaining
        while remaining > 1e-9 and not self.done:
            dt = min(self.config.physics_dt_s, remaining)
            old_ego, old_heading = self.ego_position.copy(), self.ego_heading.copy()
            old_npc, old_heads = self._npc_poses()
            accelerations = self._npc_accelerations(actor_applied)
            self._advance_npcs(accelerations, dt)
            if actor_applied is not None and self.actor_index is not None:
                desired=float(np.clip(actor_applied['lateral_speed_mps'],-.3*self.npc_speed[self.actor_index],.3*self.npc_speed[self.actor_index]))
                self.actor_lateral_speed+=float(np.clip(desired-self.actor_lateral_speed,-2.*dt,2.*dt))
                from closed_loop.actors.actor_control import lateral_bounds
                low, high = lateral_bounds(self)
                self.actor_lateral=float(np.clip(self.actor_lateral+self.actor_lateral_speed*dt, low, high))
                if (self.actor_lateral==high and self.actor_lateral_speed>0) or (self.actor_lateral==low and self.actor_lateral_speed<0):
                    self.actor_lateral_speed=0.
            self.ego_speed, distance = self._integrate_speed(self.ego_speed, applied["acceleration_mps2"], dt, self.config.max_speed_mps)
            if self.config.ego_motion_model == 'smooth_v3':
                self._advance_ego(applied, distance, dt)
            else:
                self._advance_legacy_ego(applied, distance, dt, old_ego)
            # Anchor substeps to this action's start. Repeated decimal rounding
            # at 30 Hz otherwise drifts behind the conditioning sample grid.
            self.time_s = round(before_time + execution_duration - remaining + dt, 14)
            self._detect_contact(old_ego, old_heading, old_npc, old_heads, dt)
            self.truncated = bool(self.time_s >= self.config.duration_s - 1e-9 or self.ego_s >= float(self.route_s[-1]) - 1e-6)
            if on_physics_step is not None:
                on_physics_step(self)
            remaining -= dt
        self._observation_revision += 1
        self._last_receipt["executed_duration_s"] = self.time_s - before_time
        self._last_receipt["observed_lateral_speed_mps"] = (self.ego_lateral - before_lateral) / max(1e-9, self.time_s - before_time)
        if actor_applied:
            self._last_receipt['actor_execution'].update(executed_duration_s=self.time_s-before_time,
                observed_lateral_speed_mps=(self.actor_lateral-before_actor_lateral)/max(1e-9,self.time_s-before_time))
        self._record({"requested": requested, "applied": applied})
        return self.observe(), 0., self.terminated, self.truncated, self.info()

    def _advance_legacy_ego(self, applied, distance, dt, old_ego):
        self.ego_s = min(float(self.route_s[-1]), self.ego_s + distance)
        # Preserve historical execution for saved WS and reviewed renders.
        lateral = float(np.clip(applied["lateral_speed_mps"], -.3 * self.ego_speed, .3 * self.ego_speed))
        next_lateral = self.ego_lateral + lateral * dt
        if self.config.ego_lateral_bounds_m is not None:
            low, high = self.config.ego_lateral_bounds_m
            bounded_lateral = float(np.clip(next_lateral, low, high))
            if abs(bounded_lateral - next_lateral) > 1e-9:
                self._last_receipt['lateral_boundary_hit'] = True
                self._last_receipt['clipped'] = True
            next_lateral = bounded_lateral
        self.ego_lateral = next_lateral
        self.ego_position, tangent = ego_pose(self.route, self.route_s, self.ego_s, self.ego_lateral)
        velocity = self.ego_position - old_ego
        if (np.linalg.norm(velocity) > 1e-8
                and (self._initial_speed > .5 or self.ego_s-self.config.start_s_m > .5)):
            self.ego_heading = velocity / np.linalg.norm(velocity)

    def _render_sim(self):
        positions, headings = self._npc_poses()
        return {**self._render_meta, "route": self.route, "route_s": self.route_s,
                "vehicles": self._roster, "times": np.array([self.time_s]),
                "positions": positions[None], "headings": headings[None],
                "s_history": self.npc_s[None], "speed_history": self.npc_speed[None],
                "ego_s": np.array([self.ego_s]), "ego_lane_offset": self.ego_lateral,
                "ego_positions": self.ego_position[None], "ego_headings": self.ego_heading[None],
                "active_count": np.array([np.isfinite(positions[:, 0]).sum()]), "events": []}

    def render(self, view="topdown"):
        sim = self._render_sim()
        if view == "topdown":
            return topdown_frame(self.roads, self.route, self.route_s, sim, 0)
        if view in CAMERAS:
            return camera_frame(self.roads, self.route, self.route_s, sim, 0, view)
        raise ValueError(f"unknown view {view!r}")

    def rear_traffic_context(self, *, actor_id=None):
        """Current rear telemetry, explicitly separate from the front RGB sensor.

        Project oriented body extents onto the current ego frame. Only return
        the nearest rear vehicle overlapping the ego's current lateral corridor,
        optionally restricted to the participant configured for the experiment;
        no actor roster, plan, future trajectory or rear image crosses this API.
        """
        if actor_id is None:
            actor_id = self.config.rear_traffic_actor_id
        positions, headings = self._npc_poses()
        forward = self.ego_heading
        left = np.array([-forward[1], forward[0]])
        candidates = []
        for i, vehicle in enumerate(self._roster):
            if actor_id is not None and vehicle['id'] != actor_id:
                continue
            if vehicle['category'] != 'automobile' or not np.isfinite(positions[i]).all():
                continue
            h = headings[i]
            if float(h @ forward) < .5:
                continue
            delta = positions[i] - self.ego_position
            x, y = float(delta @ forward), float(delta @ left)
            if not -80. <= x < 0.:
                continue
            a = vehicle['appearance']
            extent_x = .5 * (a['length_m'] * abs(float(h @ forward))
                              + a['width_m'] * abs(float(h @ left)))
            extent_y = .5 * (a['length_m'] * abs(float(h @ left))
                              + a['width_m'] * abs(float(h @ forward)))
            if abs(y) > .95 + extent_y:
                continue
            gap = -x - 2.3 - extent_x
            speed = float(self.npc_speed[i])
            closing = speed * float(h @ forward) - float(self.ego_speed)
            candidates.append({'bumper_gap_m': gap, 'lateral_offset_m': y,
                'speed_mps': speed, 'closing_speed_mps': closing,
                'ttc_s': max(0., gap) / closing if closing > 1e-6 else None,
                'time_headway_s': max(0., gap) / speed if speed > 1e-6 else None})
        return {'schema_version': 'driving.rear_traffic.v1',
                'source': 'current_simulator_rear_telemetry',
                'front_camera_visible': False, 'available': bool(candidates),
                'nearest_same_corridor_vehicle': min(candidates, key=lambda c: c['bumper_gap_m'])
                    if candidates else None}

    def observe(self):
        observation = {"schema_version": OBSERVATION_SCHEMA,
                       "episode_id": self.episode_id,
                       "observation_id": self.observation_id,
                       "control_period_s": self.config.dt_s,
                       "time_s": self.time_s, "ego": self.ego_state,
                       "route_remaining_m": max(0., float(self.route_s[-1]) - self.ego_s),
                       "coordinate_frames": self._coordinate_frames(),
                       "navigation": self._navigation(),
                       "camera": copy.deepcopy(self._camera_metadata.get(self.config.observation_view)) if self.config.observation_view else None}
        if self.config.rear_traffic_context_enabled:
            observation['rear_traffic'] = self.rear_traffic_context()
        if self.config.observation_view:
            observation["image"] = self.render(self.config.observation_view)
            observation["image_view"] = self.config.observation_view
        if self.config.observation_views:
            observation["images"] = {view: self.render(view) for view in self.config.observation_views}
            observation["cameras"] = {view: copy.deepcopy(self._camera_metadata[view]) for view in self.config.observation_views}
        return observation

    def info(self):
        return {"time_s": float(self.time_s), "ego": self.ego_state, "terminated": bool(self.terminated),
                "truncated": bool(self.truncated), "collision": bool(self.collisions),
                "collisions": copy.deepcopy(self.collisions), "npc_mode": "online_following",
                "route_tracking": "automatic", "emergency_events_enabled": False,
                "last_action": self.last_action.copy(), "actor_action": copy.deepcopy(self.last_actor_action),
                "execution_receipt": copy.deepcopy(self._last_receipt),
                "npc_count": len(self._roster)}

    def _record(self, action):
        self.records.append({"time_s": self.time_s, "ego": self.ego_state, "action": copy.deepcopy(action),
                             "npc_s_m": self.npc_s.tolist(), "npc_speed_mps": self.npc_speed.tolist(),
                             "actor_action": copy.deepcopy(self.last_actor_action),
                             "actor_lateral_m": self.actor_lateral})

    def snapshot(self):
        return copy.deepcopy({"schema_version": "interactive.snapshot.v1", "scene_id": self._scene_id,
                              "config": asdict(self.config), "time_s": self.time_s, "ego": self.ego_state,
                              "npc_s": self.npc_s.tolist(), "npc_speed": self.npc_speed.tolist(),
                              "actor_lateral": self.actor_lateral,
                              "actor_lateral_speed":self.actor_lateral_speed,"last_actor_action":self.last_actor_action,
                              **({'ego_motion':self._ego_motion} if self.config.ego_motion_model == 'smooth_v3' else {}),
                              "terminated": self.terminated, "truncated": self.truncated,
                              "collisions": self.collisions, "last_action": self.last_action,
                              "last_receipt": self._last_receipt, "records": self.records})

    def restore(self, snapshot):
        if snapshot.get("schema_version") != "interactive.snapshot.v1" or snapshot.get("scene_id") != self._scene_id or json.dumps(snapshot.get("config"), sort_keys=True) != json.dumps(asdict(self.config), sort_keys=True):
            raise ValueError("snapshot does not match this environment")
        checkpoint = copy.deepcopy(snapshot)
        self.time_s = float(checkpoint["time_s"])
        state = checkpoint["ego"]
        self.ego_s, self.ego_speed, self.ego_lateral = state["route_s_m"], state["speed_mps"], state["lateral_offset_m"]
        self.ego_position = np.array(state["position_xy_m"], float)
        self.ego_heading = np.array(state["heading_xy"], float)
        self._ego_motion = checkpoint.get('ego_motion')
        self.npc_s, self.npc_speed = np.array(checkpoint["npc_s"], float), np.array(checkpoint["npc_speed"], float)
        self.actor_lateral = checkpoint.get('actor_lateral', self.actor_lateral)
        self.actor_lateral_speed=checkpoint.get('actor_lateral_speed',0.)
        self.last_actor_action=checkpoint.get('last_actor_action')
        self.terminated, self.truncated = checkpoint["terminated"], checkpoint["truncated"]
        self.collisions, self.last_action, self.records = checkpoint["collisions"], checkpoint["last_action"], checkpoint["records"]
        self._last_receipt = checkpoint["last_receipt"]
        self._observation_revision += 1
        return self.observe(), self.info()

    def save_episode(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "episode.json"
        path.write_text(json.dumps({"schema_version": "interactive.episode.v1", "config": asdict(self.config),
                                    "episode_id": self.episode_id,
                                    "scenario_path": self.scenario_path, "scene_id": self._scene_id,
                                    "final_info": self.info(), "records": self.records}, ensure_ascii=False, indent=2), encoding="utf-8")
        return path


def create_interactive_env(config, *, scenario_path=None):
    if config.composed_actor_plan_path:
        from closed_loop.simulation.composed_runtime import ComposedDrivingEnv
        return ComposedDrivingEnv(config)
    if config.initial_bundle_path:
        from closed_loop.simulation.clipgt_runtime import ClipGTDrivingEnv
        return ClipGTDrivingEnv(config)
    return InteractiveEgoEnv(config, scenario_path=scenario_path)
