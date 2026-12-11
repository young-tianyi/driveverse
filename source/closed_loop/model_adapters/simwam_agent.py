"""SimWAM -> route-constrained numeric Ego adapter, independent of WM rendering.

The policy sees only the current RGB, causal Ego proprioception and route/task
navigation. No Actor state or future execution is passed to ``infer``. Static
route geometry is a known navigation task, not a future expert timing schedule.

This controls the existing automatic-route executor, not a bicycle/steering
model. Coordinate/time conversion, actuator clipping and subsequent tracking
errors are recorded separately from the raw Policy prediction.
"""

from __future__ import annotations

import base64
import bisect
import copy
from dataclasses import asdict, dataclass
import io
import json
import math
from pathlib import Path
from typing import Any, Mapping

ACTION_SCHEMA = "driving.action.v1"


def _num(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _xy(value, name):
    if len(value) != 2:
        raise ValueError(f"{name} must have exactly two coordinates")
    return [_num(value[0], name + ".x"), _num(value[1], name + ".y")]


def _clamp(value, lo, hi):
    return min(hi, max(lo, value))


def _wrap(value):
    return (value + math.pi) % (2 * math.pi) - math.pi


def _ego(value):
    state = {
        "position_xy_m": _xy(value["position_xy_m"], "ego.position_xy_m"),
        "heading_xy": _xy(value["heading_xy"], "ego.heading_xy"),
        "route_s_m": _num(value["route_s_m"], "ego.route_s_m"),
        "lateral_offset_m": _num(value["lateral_offset_m"], "ego.lateral_offset_m"),
        "speed_mps": _num(value["speed_mps"], "ego.speed_mps"),
    }
    magnitude = math.hypot(*state["heading_xy"])
    if magnitude < 1e-9 or state["speed_mps"] < 0:
        raise ValueError("ego heading must be nonzero and route speed nonnegative")
    state["heading_xy"] = [x / magnitude for x in state["heading_xy"]]
    return state


@dataclass(frozen=True)
class ControllerConfig:
    waypoint_dt_s: float = 0.25
    physics_dt_s: float = 1 / 30
    max_acceleration_mps2: float = 4.0
    max_braking_mps2: float = 8.0
    max_lateral_speed_mps: float = 1.2
    max_speed_mps: float = 18.0
    lateral_speed_fraction: float = 0.3
    projection_window_m: float = 30.0
    navigation_mode: str = "straight"
    navigation_lookahead_m: float = 20.0
    navigation_turn_threshold_rad: float = math.radians(20)
    policy_seed: int = 42
    num_steps: int = 10
    image_color_space: str = "BGR"

    def __post_init__(self):
        for name in (
            "waypoint_dt_s", "physics_dt_s", "max_acceleration_mps2", "max_braking_mps2",
            "max_speed_mps", "projection_window_m", "navigation_lookahead_m",
        ):
            if _num(getattr(self, name), name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("max_lateral_speed_mps", "lateral_speed_fraction", "navigation_turn_threshold_rad"):
            if _num(getattr(self, name), name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        if self.navigation_mode not in {"straight", "route"}:
            raise ValueError("navigation_mode must be explicitly straight or route")
        if self.image_color_space not in {"BGR", "RGB"} or self.num_steps < 1:
            raise ValueError("invalid image_color_space or num_steps")


class StaticRoute:
    """Piecewise-linear route using the executor's station/tangent convention."""

    def __init__(self, xy_m, stations_m=None):
        self.xy = [_xy(point, f"route[{i}]") for i, point in enumerate(xy_m)]
        if len(self.xy) < 2:
            raise ValueError("static route needs at least two points")
        lengths = [math.dist(a, b) for a, b in zip(self.xy, self.xy[1:])]
        if any(value <= 1e-8 for value in lengths):
            raise ValueError("route has a zero-length segment")
        if stations_m is None:
            self.s = [0.0]
            for length in lengths:
                self.s.append(self.s[-1] + length)
        else:
            self.s = [_num(value, "route station") for value in stations_m]
            if len(self.s) != len(self.xy) or abs(self.s[0]) > 1e-6:
                raise ValueError("route station count must match, starting at zero")
            if any(abs((b - a) - length) > max(1e-5, length * 1e-5)
                   for a, b, length in zip(self.s, self.s[1:], lengths)):
                raise ValueError("route stations must be geometric arc length, matching executor")

    def pose(self, station, lateral=0.0):
        station = _clamp(_num(station, "station"), self.s[0], self.s[-1])
        i = min(max(bisect.bisect_right(self.s, station) - 1, 0), len(self.s) - 2)
        delta = [self.xy[i + 1][j] - self.xy[i][j] for j in range(2)]
        length = self.s[i + 1] - self.s[i]
        tangent = [value / length for value in delta]
        center = [self.xy[i][j] + (station - self.s[i]) * tangent[j] for j in range(2)]
        return [center[0] - lateral * tangent[1], center[1] + lateral * tangent[0]], tangent

    def project(self, point, anchor_s, window_m):
        """Project locally in station, avoiding jumps onto remote route loops."""
        point = _xy(point, "target world point")
        lo, hi = max(0.0, anchor_s - window_m), min(self.s[-1], anchor_s + window_m)
        candidates = []
        for i in range(len(self.xy) - 1):
            if self.s[i + 1] < lo or self.s[i] > hi:
                continue
            _, tangent = self.pose((self.s[i] + self.s[i + 1]) / 2)
            raw_s = self.s[i] + sum((point[j] - self.xy[i][j]) * tangent[j] for j in range(2))
            station = _clamp(raw_s, max(lo, self.s[i]), min(hi, self.s[i + 1]))
            center = [self.xy[i][j] + (station - self.s[i]) * tangent[j] for j in range(2)]
            delta = [point[j] - center[j] for j in range(2)]
            lateral = -delta[0] * tangent[1] + delta[1] * tangent[0]
            candidates.append((sum(value * value for value in delta), abs(station - anchor_s), station, lateral, i))
        if not candidates:
            raise ValueError("no route segment supports current station projection")
        distance2, _, station, lateral, segment = min(candidates)
        return {"s_m": station, "d_m": lateral, "distance_to_centerline_m": math.sqrt(distance2), "segment_index": segment}


def interpolate_policy_xy(points, time_s, waypoint_dt_s=0.25):
    """Linear interpolation at the actual control duration, retaining 4Hz grid."""
    clean = [_xy(point, f"policy[{i}]") for i, point in enumerate(points)]
    time_s = _num(time_s, "lookahead time")
    waypoint_dt_s = _num(waypoint_dt_s, "waypoint dt")
    if not clean or waypoint_dt_s <= 0 or time_s <= 0:
        raise ValueError("nonempty future trajectory, positive time and dt required")
    if time_s > len(clean) * waypoint_dt_s + 1e-9:
        raise ValueError("control duration exceeds available policy horizon; no extrapolation")
    grid = [[0.0, 0.0]] + clean
    fractional = time_s / waypoint_dt_s
    low = min(int(math.floor(fractional)), len(grid) - 1)
    high = min(low + 1, len(grid) - 1)
    alpha = fractional - low
    return [grid[low][j] * (1 - alpha) + grid[high][j] * alpha for j in range(2)]


def _integrate(speed, acceleration, duration, maximum):
    end = _clamp(speed + acceleration * duration, 0.0, maximum)
    if acceleration == 0:
        return end, speed * duration
    transition = min(duration, max(0.0, ((0.0 if acceleration < 0 else maximum) - speed) / acceleration))
    if 0 <= speed + acceleration * duration <= maximum:
        transition = duration
    distance = speed * transition + 0.5 * acceleration * transition ** 2 + end * (duration - transition)
    return end, max(0.0, distance)


class RouteTrajectoryTracker:
    def __init__(self, route: StaticRoute, config=None):
        self.route = route
        self.config = config if isinstance(config, ControllerConfig) else ControllerConfig(**dict(config or {}))
        self.limits = {"acceleration_mps2": [-self.config.max_braking_mps2, self.config.max_acceleration_mps2],
                       "lateral_speed_mps": [-self.config.max_lateral_speed_mps, self.config.max_lateral_speed_mps],
                       "speed_mps": [0.0, self.config.max_speed_mps]}
        self.physics_dt_s = self.config.physics_dt_s

    def reset_limits(self, metadata):
        for key in self.limits:
            if key in metadata.get("limits", {}):
                pair = [_num(value, "limit") for value in metadata["limits"][key]]
                if len(pair) != 2 or pair[0] > pair[1]:
                    raise ValueError("invalid executor limits")
                self.limits[key] = pair
        if "physics_period_s" in metadata:
            self.physics_dt_s = _num(metadata["physics_period_s"], "physics period")
            if self.physics_dt_s <= 0:
                raise ValueError("physics period must be positive")

    def action(self, points, observation):
        state = _ego(observation["ego"])
        duration = _num(observation["control_period_s"], "control period")
        local = interpolate_policy_xy(points, duration, self.config.waypoint_dt_s)
        hx, hy = state["heading_xy"]
        x, y = state["position_xy_m"]
        target_world = [x + hx * local[0] - hy * local[1], y + hy * local[0] + hx * local[1]]
        projected = self.route.project(target_world, state["route_s_m"], self.config.projection_window_m)
        delta_s = projected["s_m"] - state["route_s_m"]
        delta_d = projected["d_m"] - state["lateral_offset_m"]
        raw = {"acceleration_mps2": 2 * (delta_s - state["speed_mps"] * duration) / duration ** 2,
               "lateral_speed_mps": delta_d / duration}
        applied = {name: _clamp(value, *self.limits[name]) for name, value in raw.items()}
        observation_id = observation.get("observation_id")
        if not isinstance(observation_id, str) or not observation_id:
            raise ValueError("current observation_id is required")
        action = {"schema_version": ACTION_SCHEMA, "observation_id": observation_id,
                  "action_id": "simwam:" + observation_id, "valid_for_s": duration, **applied}
        # Predict only the tracker/executor response, not an Actor/WM future.
        speed, station, lateral = state["speed_mps"], state["route_s_m"], state["lateral_offset_m"]
        remaining, lateral_limited = duration, False
        while remaining > 1e-10:
            step = min(remaining, self.physics_dt_s)
            speed, distance = _integrate(speed, applied["acceleration_mps2"], step, self.limits["speed_mps"][1])
            station = min(self.route.s[-1], station + distance)
            actual_lat = _clamp(applied["lateral_speed_mps"], -self.config.lateral_speed_fraction * speed,
                                self.config.lateral_speed_fraction * speed)
            lateral_limited |= abs(actual_lat - applied["lateral_speed_mps"]) > 1e-9
            lateral += actual_lat * step
            remaining -= step
        expected_world, _ = self.route.pose(station, lateral)
        trace = {"control_period_s": duration, "waypoint_dt_s": self.config.waypoint_dt_s,
                 "target_policy_ego_xy_m": local, "target_world_xy_m": target_world,
                 "target_route_projection": projected, "current_route_s_m": state["route_s_m"],
                 "current_lateral_m": state["lateral_offset_m"], "current_route_speed_mps": state["speed_mps"],
                 "requested_unclipped_action": raw, "agent_limited_action": action,
                 "agent_clipped": {name: abs(raw[name] - applied[name]) > 1e-9 for name in raw},
                 "executor_speed_dependent_lateral_limiting_predicted": lateral_limited,
                 "expected_numeric_end": {"position_xy_m": expected_world, "route_s_m": station,
                                          "lateral_offset_m": lateral, "speed_mps": speed},
                 "expected_endpoint_error_to_policy_m": math.dist(expected_world, target_world),
                 "reverse_route_progress_requested": delta_s < -1e-6,
                 "route_projection_station_window_m": self.config.projection_window_m,
                 "semantics": "constant route acceleration and route-left speed, automatic route tracking; no free steering"}
        return action, trace


class CausalEgoHistory:
    """Causal position derivatives; quadratic backward estimate after 3 states."""

    def __init__(self):
        self.states = []

    def add(self, time_s, ego):
        sample = {"time_s": _num(time_s, "executed time"), "ego": _ego(ego)}
        if self.states and sample["time_s"] < self.states[-1]["time_s"] - 1e-9:
            raise ValueError("execution history must be chronological; future/past reordering refused")
        if self.states and abs(sample["time_s"] - self.states[-1]["time_s"]) <= 1e-9:
            if sample["ego"] != self.states[-1]["ego"]:
                raise ValueError("different executed states at the same timestamp")
            return
        self.states.append(sample)
        self.states = self.states[-8:]

    def proprio(self, current_time_s, route):
        if not self.states or any(row["time_s"] > current_time_s + 1e-9 for row in self.states):
            raise ValueError("proprio requires current/past actual states only")
        current = self.states[-1]
        if abs(current["time_s"] - current_time_s) > 1e-9:
            raise ValueError("current state is missing from causal history")
        state = current["ego"]
        if len(self.states) == 1:
            _, tangent = route.pose(state["route_s_m"])
            velocity = [state["speed_mps"] * value for value in tangent]
            acceleration = [0.0, 0.0]
            provenance = "reset: route-speed/tangent, zero lateral speed and zero acceleration startup prior"
        elif len(self.states) == 2:
            before = self.states[-2]
            interval = current["time_s"] - before["time_s"]
            average = [(state["position_xy_m"][j] - before["ego"]["position_xy_m"][j]) / interval for j in range(2)]
            _, tangent = route.pose(before["ego"]["route_s_m"])
            initial = [before["ego"]["speed_mps"] * value for value in tangent]
            velocity = [2 * average[j] - initial[j] for j in range(2)]
            acceleration = [(velocity[j] - initial[j]) / interval for j in range(2)]
            provenance = "two executed states: constant-acceleration estimate using prior route-speed/tangent"
        else:
            rows = self.states[-3:]
            # Translate the time origin for numerical conditioning.
            times = [row["time_s"] - current_time_s for row in rows]
            velocity, acceleration = [0.0, 0.0], [0.0, 0.0]
            for i, row in enumerate(rows):
                other = [j for j in range(3) if j != i]
                denominator = (times[i] - times[other[0]]) * (times[i] - times[other[1]])
                derivative = -(times[other[0]] + times[other[1]]) / denominator
                for axis in range(2):
                    p = row["ego"]["position_xy_m"][axis] - state["position_xy_m"][axis]
                    velocity[axis] += derivative * p
                    acceleration[axis] += 2 * p / denominator
            provenance = "backward quadratic derivative of last three actual executed world positions"
        hx, hy = state["heading_xy"]
        local = [hx * velocity[0] + hy * velocity[1], -hy * velocity[0] + hx * velocity[1],
                 hx * acceleration[0] + hy * acceleration[1], -hy * acceleration[0] + hx * acceleration[1]]
        return local, {"provenance": provenance, "world_velocity_mps": velocity,
                       "world_acceleration_mps2": acceleration,
                       "used_execution_times_s": [row["time_s"] for row in self.states[-3:]],
                       "rotation": "world linear velocity/acceleration rotated into CURRENT ego heading; no future Actor inputs"}


class SimWAMDrivingAgent:
    """Implements the deployed DrivingAgent.reset/act protocol.

    Supply an already-loaded adapter to share its checkpoint/VAE. Root may call
    observe_executed_state on physics substeps, and must call record_execution
    after each env.step to attach actual receipts. Neither method accesses Actors.
    """

    def __init__(self, adapter, *, route_xy_m=None, route_s_m=None, log_dir=None,
                 config=None, image_resolver=None):
        self.adapter = adapter
        self.config = config if isinstance(config, ControllerConfig) else ControllerConfig(**dict(config or {}))
        self.route = StaticRoute(route_xy_m, route_s_m) if route_xy_m is not None else None
        self.tracker = RouteTrajectoryTracker(self.route, self.config) if self.route else None
        self.log_dir = Path(log_dir) if log_dir else None
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        self.image_resolver = image_resolver
        self.history = CausalEgoHistory()
        self.records = []
        self._last_observation_id = None
        self._pending = None
        self.metadata = {}

    def bind_environment(self, core):
        # Explicitly read static task geometry only. No _roster, actor plan,
        # NPC tracks, future states, renderer or model is accessed here.
        self.route = StaticRoute(core.route, core.route_s)
        self.tracker = RouteTrajectoryTracker(self.route, self.config)

    def reset(self, metadata=None):
        self.metadata = copy.deepcopy(dict(metadata or {}))
        self.history = CausalEgoHistory()
        self.records, self._pending, self._last_observation_id = [], None, None
        if self.tracker:
            self.tracker.reset_limits(self.metadata)
        for row in self.metadata.get("executed_motion_history", []):
            self.history.add(row["time_s"], row["ego"])
        self._log({"event": "reset", "config": asdict(self.config),
                   "executor_metadata": self.metadata, "policy_input_whitelist": ["current RGB", "causal Ego state4", "task navigation4"]})

    def observe_executed_state(self, time_s, ego):
        self.history.add(time_s, ego)

    def _log(self, record):
        if self.log_dir:
            with (self.log_dir / "controller_trace.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def _navigation(self, state):
        if self.config.navigation_mode == "straight":
            return [0, 1, 0, 0], {"source": "explicit straight task instruction, not inferred expert future"}
        _, now = self.route.pose(state["route_s_m"])
        remaining = self.route.s[-1] - state["route_s_m"]
        _, later = self.route.pose(min(self.route.s[-1], state["route_s_m"] + self.config.navigation_lookahead_m))
        angle = _wrap(math.atan2(later[1], later[0]) - math.atan2(now[1], now[0]))
        if remaining < 1.0 or abs(angle) > math.radians(135):
            nav = [0, 0, 0, 1]
        elif angle > self.config.navigation_turn_threshold_rad:
            nav = [1, 0, 0, 0]
        elif angle < -self.config.navigation_turn_threshold_rad:
            nav = [0, 0, 1, 0]
        else:
            nav = [0, 1, 0, 0]
        return nav, {"source": "known static-route tangent change", "lookahead_m": self.config.navigation_lookahead_m,
                     "tangent_change_rad": angle, "remaining_route_m": remaining}

    def _image(self, observation):
        if self.image_resolver is not None:
            return Path(self.image_resolver(observation)), {"source": "explicit current-image resolver"}
        if observation.get("image_path"):
            path = Path(observation["image_path"])
            if not path.is_file():
                raise FileNotFoundError(f"current Policy image is missing: {path}")
            return path, {"source": "current image_path"}
        if self.log_dir is None:
            raise ValueError("log_dir or explicit image_path/resolver required to persist current image")
        from PIL import Image
        folder = self.log_dir / "current_inputs"
        folder.mkdir(exist_ok=True)
        target = folder / f"{len(self.records):06d}.png"
        if observation.get("image_jpeg_base64"):
            content = base64.b64decode(observation["image_jpeg_base64"], validate=True)
            with Image.open(io.BytesIO(content)) as image:
                image.convert("RGB").save(target)
            source = "decoded current upstream JPEG -> lossless PNG; upstream JPEG compression retained"
        elif observation.get("image") is not None:
            import numpy as np
            array = np.asarray(observation["image"])
            if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
                raise ValueError("current image must be uint8 HWC3")
            if self.config.image_color_space == "BGR":
                array = array[:, :, ::-1]
            Image.fromarray(array).save(target)
            source = "current uint8 array -> lossless PNG; input color=" + self.config.image_color_space
        else:
            raise ValueError("current RGB observation is missing")
        return target, {"source": source}

    def act(self, observation):
        if self.tracker is None:
            raise ValueError("static executor route must be provided or bound before act")
        identifier = observation.get("observation_id")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("current observation_id is required")
        if identifier == self._last_observation_id and identifier is not None:
            raise ValueError("duplicate observation_id; do not infer/execute the same observation twice")
        time_s = _num(observation["time_s"], "observation time")
        if self._pending is not None:
            # Compatibility with the existing AgentRunner, which has no receipt
            # callback into the Agent. Root's explicit record_execution call is
            # preferred because it can verify the actual applied action.
            self.record_execution(observation)
        self.history.add(time_s, observation["ego"])
        proprio, provenance = self.history.proprio(time_s, self.route)
        nav, nav_provenance = self._navigation(_ego(observation["ego"]))
        image_path, image_provenance = self._image(observation)
        response = self.adapter.infer(image_path, proprio, nav,
                                      seed=self.config.policy_seed, num_steps=self.config.num_steps)
        points = copy.deepcopy(response["predicted_trajectory"])
        action, tracking = self.tracker.action(points, observation)
        record = {"event": "decision", "index": len(self.records), "observation_id": identifier,
                  "time_s": time_s, "ego": copy.deepcopy(observation["ego"]),
                  "policy_checkpoint": copy.deepcopy(getattr(self.adapter, "checkpoint_info", None)),
                  "image_path": str(image_path), "image_provenance": image_provenance,
                  "proprio4": proprio, "proprio_provenance": provenance,
                  "navigation4": nav, "navigation_provenance": nav_provenance,
                  "raw_policy_trajectory_ego_xy_m": points, "policy_input_metadata": copy.deepcopy(response.get("input_metadata", {})),
                  "tracking": tracking, "action_sent": action, "execution": None}
        self.records.append(record)
        self._pending = record
        self._last_observation_id = identifier
        self._log(record)
        return action

    def record_execution(self, observation, info=None):
        """Attach actual env.step state/receipt; do not mistake prediction for execution."""
        self.history.add(observation["time_s"], observation["ego"])
        if self._pending is None:
            raise ValueError("there is no pending Policy action to match an execution")
        record = self._pending
        elapsed = _num(observation["time_s"], "execution time") - record["time_s"]
        if elapsed <= 0:
            raise ValueError("execution must advance the simulation clock")
        state = _ego(observation["ego"])
        local_target = interpolate_policy_xy(record["raw_policy_trajectory_ego_xy_m"], elapsed, self.config.waypoint_dt_s)
        before = _ego(record["ego"])
        x, y = before["position_xy_m"]
        hx, hy = before["heading_xy"]
        target_world = [x + hx * local_target[0] - hy * local_target[1], y + hy * local_target[0] + hx * local_target[1]]
        receipt = copy.deepcopy((info or {}).get("execution_receipt"))
        execution = {"event": "execution", "decision_index": record["index"], "time_s": observation["time_s"],
                     "elapsed_s": elapsed, "end_ego": state, "environment_receipt": receipt,
                     "requested_control_period_s": record["action_sent"]["valid_for_s"],
                     "control_period_completed": abs(elapsed - record["action_sent"]["valid_for_s"]) <= 1e-8,
                     "applied_action": (receipt or {}).get("applied_action", (info or {}).get("last_action")),
                     "applied_action_verified": bool(receipt and "applied_action" in receipt),
                     "tracking_endpoint_error_m": math.dist(state["position_xy_m"], target_world),
                     "target_policy_world_at_actual_elapsed_xy_m": target_world,
                     "route_s_error_to_control_target_m": state["route_s_m"] - record["tracking"]["target_route_projection"]["s_m"],
                     "lateral_error_to_control_target_m": state["lateral_offset_m"] - record["tracking"]["target_route_projection"]["d_m"],
                     "observed_route_lateral_speed_mps": (state["lateral_offset_m"] - before["lateral_offset_m"]) / elapsed}
        record["execution"] = execution
        self._pending = None
        self._log(execution)
        return execution


def create_agent(settings):
    """Pipeline factory; model construction occurs only when explicitly called."""
    try:
        from .simwam_official import SimWAMWaymoAdapter
    except ImportError:
        from official_adapter import SimWAMWaymoAdapter
    settings = dict(settings)
    adapter = SimWAMWaymoAdapter(**settings["official_adapter"])
    return SimWAMDrivingAgent(adapter, route_xy_m=settings.get("route_xy_m"), route_s_m=settings.get("route_s_m"),
                             log_dir=settings.get("log_dir"), config=settings.get("controller"))
