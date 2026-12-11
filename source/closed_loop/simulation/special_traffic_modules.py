"""Independent controllers and map helpers for non-mainline road users."""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from closed_loop.simulation.trajectory_modules import (
    PEDESTRIAN_SPEEDS_MPS,
    intersection_crossing_profile,
    intersection_merge_profile,
    parking_departure_profile,
    pedestrian_crossing_profile,
    pedestrian_speed,
    speed_recovery_profile,
)


SPECIAL_EVENT_KINDS = {
    "intersection_crossing",
    "intersection_merge",
    "parking_pullout",
    "pedestrian_crossing",
}

PEDESTRIAN_BEHAVIORS = frozenset(PEDESTRIAN_SPEEDS_MPS)


def normalize_pedestrian_behavior(value: Any) -> str:
    """Return a supported pedestrian behaviour name.

    Director output is user supplied JSON, so an unknown label must not leak
    into the executor.  Falling back to the decisive profile keeps the actor
    deterministic while the original request can still be retained by the
    caller's provenance record.
    """
    value = str(value or "decisive").strip().lower()
    aliases = {
        "fast": "decisive", "decisive_crossing": "decisive",
        "cautious": "slow", "slow_crossing": "slow",
        "hesitation": "hesitant", "hesitant_crossing": "hesitant",
    }
    value = aliases.get(value, value)
    return value if value in PEDESTRIAN_BEHAVIORS else "decisive"


def pedestrian_dimensions(spec: Mapping[str, Any]) -> tuple[float, float, float]:
    """Clamp pedestrian height, body length and width to plausible metric sizes."""
    height = float(np.clip(spec.get("height_m", 1.72), 1.35, 2.15))
    length = float(np.clip(spec.get("body_length_m", 0.68), 0.45, 0.95))
    width = float(np.clip(spec.get("body_width_m", 0.42), 0.28, 0.65))
    return height, length, width


def detect_route_intersections(route: np.ndarray, route_s: np.ndarray,
                               roads: list[Mapping[str, Any]], *,
                               max_distance_m: float = 12.0,
                               max_parallel_dot: float = 0.58) -> list[dict[str, float]]:
    """Find stable route stations where a side road crosses/joins the route.

    It deliberately returns geometric candidates only. The event planner
    still selects one inside the clip and the trajectory executor arbitrates
    the resulting occupied zone against traffic.
    """
    candidates: list[dict[str, float]] = []
    route = np.asarray(route, float)
    route_s = np.asarray(route_s, float)
    for road in roads:
        xy = np.asarray(road.get("xy", []), float)
        if len(xy) < 2:
            continue
        stride = max(1, len(xy) // 100)
        for index in range(0, len(xy) - 1, stride):
            point = xy[index]
            route_index = int(np.argmin(np.linalg.norm(route - point, axis=1)))
            distance = float(np.linalg.norm(route[route_index] - point))
            if distance > max_distance_m:
                continue
            road_tangent = xy[min(index + 1, len(xy) - 1)] - xy[max(index - 1, 0)]
            road_tangent /= max(float(np.linalg.norm(road_tangent)), 1e-9)
            route_tangent = route[min(route_index + 1, len(route) - 1)] - route[max(route_index - 1, 0)]
            route_tangent /= max(float(np.linalg.norm(route_tangent)), 1e-9)
            dot = float(np.dot(road_tangent, route_tangent))
            if abs(dot) > max_parallel_dot:
                continue
            cross = float(route_tangent[0] * road_tangent[1] - route_tangent[1] * road_tangent[0])
            candidates.append({
                "route_s_m": float(route_s[route_index]),
                "distance_m": distance,
                "side_sign": 1.0 if cross >= 0 else -1.0,
                "road_heading_dot": dot,
            })
    candidates.sort(key=lambda item: (item["route_s_m"], item["distance_m"]))
    deduplicated: list[dict[str, float]] = []
    for candidate in candidates:
        if deduplicated and abs(candidate["route_s_m"] - deduplicated[-1]["route_s_m"]) < 24.0:
            if candidate["distance_m"] < deduplicated[-1]["distance_m"]:
                deduplicated[-1] = candidate
            continue
        deduplicated.append(candidate)
    return deduplicated


def plan_special_events(route: np.ndarray, route_s: np.ndarray,
                        roads: list[Mapping[str, Any]], start_s: float,
                        duration_s: float, ego_speed_mps: float,
                        lane_count: int, *, seed: int = 0) -> list[dict[str, Any]]:
    """Choose one route-aware special event that fits the available clip.

    Conflict reservations deliberately stop ego and several traffic lanes.
    Planning several such events into one short clip often made later actors
    impossible to reach safely, so automatic planning emits at most one. A
    ScenarioSpec can still explicitly request a reviewed sequence.
    """
    rng = np.random.default_rng(seed)
    duration_s = float(duration_s)
    if duration_s < 18.0:
        return []
    candidates = [item for item in detect_route_intersections(route, route_s, roads)
                  if start_s + 22.0 <= item["route_s_m"]
                  <= start_s + ego_speed_mps * max(0.0, duration_s - 13.0)]
    if not candidates:
        return []
    first = candidates[0]
    choices: list[dict[str, Any]] = [
        {"id": "JUNCTION_1", "kind": "intersection_crossing",
         "route_s_m": round(first["route_s_m"], 2), "side_sign": first["side_sign"],
         "activation_distance_m": 22.0, "crossing_speed_mps": 4.2,
         "maneuver_duration_s": 5.5},
        {"id": "JUNCTION_1", "kind": "intersection_merge",
         "route_s_m": round(first["route_s_m"], 2), "side_sign": first["side_sign"],
         "activation_distance_m": 20.0, "maneuver_duration_s": 7.0},
    ]
    if lane_count >= 4:
        choices.append({
            "id": "PARKING_1", "kind": "parking_pullout",
            "route_s_m": round(first["route_s_m"], 2), "side_sign": -1.0,
            "activation_distance_m": 18.0, "vehicle_speed_mps": 4.5,
            "maneuver_duration_s": 5.5,
        })
    # Pedestrians need a much longer empty-road reservation. Include only
    # behaviours whose full crossing and ego approach fit this clip.
    road_half_width = max(3.5, lane_count * 3.5 / 2.0)
    pedestrian_half_width = road_half_width + 1.5
    for behavior, speed in PEDESTRIAN_SPEEDS_MPS.items():
        _profile, crossing_time = pedestrian_lateral_profile(
            np.asarray([0.0, 1.0]), 0.0, 1.0,
            pedestrian_half_width, speed)
        activation_distance = 22.0
        approach_time = max(0.0, first["route_s_m"] - start_s - activation_distance) / max(ego_speed_mps, 1.0)
        if approach_time + 3.0 + crossing_time + 2.0 <= duration_s:
            choices.append({
                "id": "PEDESTRIAN_1", "kind": "pedestrian_crossing",
                "route_s_m": round(first["route_s_m"], 2),
                "side_sign": float(rng.choice([-1.0, 1.0])),
                "pedestrian_type": behavior, "pedestrian_speed_mps": speed,
                "activation_distance_m": activation_distance,
            })
    return [choices[int(rng.integers(len(choices)))]]


def brake_hold_speed_profile(times: np.ndarray, start_time_s: float,
                             release_time_s: float, initial_speed_mps: float,
                             cruise_speed_mps: float, *,
                             brake_duration_s: float = 2.6,
                             recovery_duration_s: float = 3.0,
                             decel_mps2: float = -4.2) -> np.ndarray:
    """Brake smoothly, wait for a conflict zone to clear, then recover."""
    times = np.asarray(times, float)
    brake_end = float(start_time_s) + max(1.2, float(brake_duration_s))
    held = speed_recovery_profile(
        times, float(start_time_s), initial_speed_mps, 0.0,
        decel_mps2=decel_mps2, brake_duration_s=brake_end - float(start_time_s),
        recovery_duration_s=1.0, minimum_speed_mps=0.0)
    out = held.copy()
    out[(times >= brake_end) & (times < float(release_time_s))] = 0.0
    if float(release_time_s) <= float(times[-1]):
        recovery = speed_recovery_profile(
            times, float(release_time_s), 0.0, cruise_speed_mps,
            decel_mps2=-1.0, brake_duration_s=1.2,
            recovery_duration_s=recovery_duration_s, minimum_speed_mps=0.0)
        mask = times >= float(release_time_s)
        out[mask] = recovery[mask]
    out[times < float(start_time_s)] = float(cruise_speed_mps)
    return np.clip(out, 0.0, 14.0)


def vehicle_lateral_profile(kind: str, times: np.ndarray, start_time_s: float,
                            side_sign: float, road_half_width_m: float,
                            target_lane_offset_m: float,
                            duration_s: float) -> np.ndarray:
    """Dispatch the lateral controller for one vehicle special-event type."""
    if kind == "intersection_crossing":
        return intersection_crossing_profile(
            times, start_time_s, duration_s,
            side_sign * (road_half_width_m + 3.0),
            -side_sign * (road_half_width_m + 3.0))
    if kind == "intersection_merge":
        return intersection_merge_profile(
            times, start_time_s, duration_s,
            side_sign * (road_half_width_m + 7.0), target_lane_offset_m)
    if kind == "parking_pullout":
        return parking_departure_profile(
            times, start_time_s, side_sign * (road_half_width_m + 2.0),
            target_lane_offset_m, duration_s)
    raise ValueError(f"unsupported vehicle special-event kind: {kind}")


def intersection_merge_path(times: np.ndarray, start_time_s: float,
                            duration_s: float, station_m: float,
                            side_sign: float, road_half_width_m: float,
                            target_lane_offset_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Return a perpendicular approach followed by a smooth 90-degree turn."""
    times = np.asarray(times, float)
    duration = max(6.0, float(duration_s))
    u = np.clip((times - float(start_time_s)) / duration, 0.0, 1.0)
    # Preserve a forward velocity after the turn. A zero-end-velocity
    # smoothstep made an otherwise clear mainline merge appear to stop.
    smooth_u = u * u * (2.0 - u)
    p0 = np.asarray([station_m - 12.0, side_sign * (road_half_width_m + 7.0)])
    p1 = np.asarray([station_m - 12.0, side_sign * (road_half_width_m - 2.0)])
    p2 = np.asarray([station_m + 4.0, target_lane_offset_m])
    p3 = np.asarray([station_m + 18.0, target_lane_offset_m])
    v = smooth_u[:, None]
    path = ((1.0 - v) ** 3 * p0 + 3.0 * (1.0 - v) ** 2 * v * p1
            + 3.0 * (1.0 - v) * v**2 * p2 + v**3 * p3)
    return path[:, 0], path[:, 1]


def pedestrian_lateral_profile(times: np.ndarray, start_time_s: float,
                               side_sign: float, road_half_width_m: float,
                               speed_mps: float) -> tuple[np.ndarray, float]:
    """Return a walking path with a bounded cruise speed and smooth starts.

    Slow pedestrians pause briefly halfway across. Other types ramp up, walk
    at their declared speed, then slow before reaching the opposite curb.
    """
    times = np.asarray(times, float)
    start = side_sign * road_half_width_m
    end = -side_sign * road_half_width_m
    distance = abs(end - start)
    speed = max(float(speed_mps), 0.25)
    ramp_s = min(1.0, max(0.35, distance / (4.0 * speed)))
    ramp_distance = 0.5 * speed * ramp_s
    elapsed = np.maximum(0.0, times - float(start_time_s))

    def smoothstep_integral(u: np.ndarray) -> np.ndarray:
        x = np.clip(u, 0.0, 1.0)
        return x**6 - 3.0 * x**5 + 2.5 * x**4

    if speed < 1.7:
        pause_s = 1.5
        half = distance * 0.5
        cruise_s = max(0.0, (half - 2.0 * ramp_distance) / speed)
        t1 = ramp_s
        t2 = t1 + cruise_s
        t3 = t2 + ramp_s
        t4 = t3 + pause_s
        t5 = t4 + ramp_s
        t6 = t5 + cruise_s
        duration = t6 + ramp_s
        traveled = np.empty_like(elapsed)
        mask = elapsed < t1
        traveled[mask] = speed * ramp_s * smoothstep_integral(elapsed[mask] / ramp_s)
        mask = (elapsed >= t1) & (elapsed < t2)
        traveled[mask] = ramp_distance + speed * (elapsed[mask] - t1)
        mask = (elapsed >= t2) & (elapsed < t3)
        u = (elapsed[mask] - t2) / ramp_s
        traveled[mask] = half - ramp_distance + speed * ramp_s * (u - smoothstep_integral(u))
        mask = (elapsed >= t3) & (elapsed < t4)
        traveled[mask] = half
        mask = (elapsed >= t4) & (elapsed < t5)
        traveled[mask] = half + speed * ramp_s * smoothstep_integral((elapsed[mask] - t4) / ramp_s)
        mask = (elapsed >= t5) & (elapsed < t6)
        traveled[mask] = half + ramp_distance + speed * (elapsed[mask] - t5)
        mask = elapsed >= t6
        remaining_u = np.maximum(0.0, (duration - elapsed[mask]) / ramp_s)
        traveled[mask] = distance - speed * ramp_s * smoothstep_integral(remaining_u)
    else:
        cruise_s = max(0.0, (distance - 2.0 * ramp_distance) / speed)
        duration = 2.0 * ramp_s + cruise_s
        ramp_end = ramp_s + cruise_s
        traveled = np.empty_like(elapsed)
        mask = elapsed < ramp_s
        traveled[mask] = speed * ramp_s * smoothstep_integral(elapsed[mask] / ramp_s)
        mask = (elapsed >= ramp_s) & (elapsed < ramp_end)
        traveled[mask] = ramp_distance + speed * (elapsed[mask] - ramp_s)
        mask = elapsed >= ramp_end
        remaining_u = np.maximum(0.0, (duration - elapsed[mask]) / ramp_s)
        traveled[mask] = distance - speed * ramp_s * smoothstep_integral(remaining_u)
    fraction = np.clip(traveled / max(distance, 1e-6), 0.0, 1.0)
    return start + (end - start) * fraction, duration


def find_clear_conflict_start(times: np.ndarray, s_history: np.ndarray,
                              vehicles: list[dict[str, Any]], station_m: float,
                              requested_start_s: float, *,
                              clear_radius_m: float = 10.0,
                              zone_back_m: float | None = None,
                              zone_front_m: float | None = None,
                              conflict_lane_ids: set[str] | None = None,
                              clear_duration_s: float = 0.8,
                              max_wait_s: float = 9.0) -> float | None:
    """Find a short clear interval before reserving a route conflict zone.

    Approaching traffic can be stopped at a safe upstream line. Vehicles
    already inside the core must first clear it; delaying the entrant without
    extending the subsequent reservation was the source of several overlaps.
    """
    times = np.asarray(times, float)
    history = np.asarray(s_history, float)
    if len(times) < 2 or history.ndim != 2:
        return None
    first = int(np.clip(np.searchsorted(times, float(requested_start_s)), 0, len(times) - 1))
    last = min(len(times) - 1, first + int(math.ceil(max_wait_s * FPS_FOR_CONFLICT(times))))
    window = max(1, int(math.ceil(clear_duration_s * FPS_FOR_CONFLICT(times))))
    for candidate in range(first, max(first + 1, last - window + 2)):
        end = min(len(times), candidate + window)
        occupied = False
        for vi, vehicle in enumerate(vehicles[:history.shape[1]]):
            if vehicle.get("entity_type") == "pedestrian" or vehicle.get("special_event_id"):
                continue
            if conflict_lane_ids is not None and str(vehicle.get("lane")) not in conflict_lane_ids:
                continue
            values = history[candidate:end, vi]
            back = float(clear_radius_m if zone_back_m is None else zone_back_m)
            front = float(clear_radius_m if zone_front_m is None else zone_front_m)
            occupied_values = np.isfinite(values) & (values >= float(station_m) - back) & (
                values <= float(station_m) + front)
            if np.any(occupied_values):
                occupied = True
                break
        if not occupied:
            return float(times[candidate])
    return None


def FPS_FOR_CONFLICT(times: np.ndarray) -> float:
    """Infer the sample rate from a regular simulation time vector."""
    if len(times) < 2:
        return 10.0
    dt = float(np.median(np.diff(times)))
    return 1.0 / max(dt, 1e-6)


def hold_traffic_for_conflict(times: np.ndarray, s_history: np.ndarray,
                              ego_s: np.ndarray, vehicles: list[dict[str, Any]],
                              positions: np.ndarray, headings: np.ndarray,
                              route: np.ndarray, route_s: np.ndarray,
                              event_route_s: float, event_start_s: float,
                              event_end_s: float, *, ego_lane_offset_m: float,
                              ego_brake_start_s: float | None = None,
                              ego_standoff_m: float = 8.0,
                              ego_min_speed_mps: float = 0.0,
                              conflict_lane_ids: set[str] | None = None,
                              ego_release_time_s: float | None = None,
                              ego_hold_at_stop_line: bool = True,
                              ego_brake_duration_s: float = 3.0,
                              ego_recovery_duration_s: float = 3.2,
                              ego_decel_mps2: float = -3.8,
                              fixed_ego_boundary: bool = False,
                              moving_merge: bool = False,
                              duration_s: float,
                              zone_back_m: float = 26.0,
                              zone_front_m: float = 26.0) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Apply separate brake/hold/recovery controllers near a reserved zone.

    Only actors whose baseline route-coordinate path enters the swept zone
    during the event are altered. The route-relative stop controllers keep
    actor identities fixed and reproject their complete positions/headings.
    """
    from closed_loop.simulation.trajectory_modules import integrate_speed_profile

    times = np.asarray(times, float)
    controlled_ids: list[str] = []
    left = float(event_route_s) - float(zone_back_m)
    right = float(event_route_s) + float(zone_front_m)
    traffic_start = float(event_start_s) - 3.5
    first = int(np.clip(np.searchsorted(times, traffic_start), 0, len(times) - 1))
    release = float(event_end_s + 1.0)
    # Traffic actors keep their reservation through the complete maneuver,
    # while ego may resume as soon as the moving actor has cleared the ego
    # lane.  Special modules can provide this shorter, physically checked
    # ego release time to avoid the old full-window stop.
    ego_release = float(ego_release_time_s) if ego_release_time_s is not None else release
    for vi, vehicle in enumerate(vehicles):
        # A same-direction merge is a moving leader, not a closed junction.
        # Its followers use the shared distance/TTC controller after the
        # merge path is materialized; do not reserve the entire event as a
        # static stop line.
        if vi >= s_history.shape[1]:
            continue
        if moving_merge:
            # Keep a front vehicle in the conflict lane controlled so it
            # cannot cross ego's merge path. Followers behind ego remain on
            # the common distance/TTC policy and are never parked by the
            # junction reservation.
            series_preview = s_history[:, vi]
            finite_preview = np.flatnonzero(np.isfinite(series_preview))
            ego_preview = float(ego_s[min(int(finite_preview[0]) if len(finite_preview) else 0, len(ego_s) - 1)])
            first_preview = float(series_preview[int(finite_preview[0])]) if len(finite_preview) else float("nan")
            if not np.isfinite(first_preview) or first_preview < ego_preview:
                continue
        if (vehicle.get("entity_type") == "pedestrian" or vehicle.get("special_event_id")):
            continue
        if conflict_lane_ids is not None and str(vehicle.get("lane")) not in conflict_lane_ids:
            continue
        direction = int(vehicle.get("direction", 1))
        series = s_history[:, vi]
        finite = np.isfinite(series)
        if finite.sum() < 2:
            continue
        if direction > 0:
            enter = np.flatnonzero(finite & (series >= left))
            inside = np.flatnonzero(finite & (series <= right))
        else:
            enter = np.flatnonzero(finite & (series <= right))
            inside = np.flatnonzero(finite & (series >= left))
        if not len(enter) or not len(inside):
            continue
        if times[first] > event_end_s or not finite[first]:
            continue
        if first > 0:
            dt = max(float(times[first] - times[first - 1]), 1e-6)
            initial_speed = float(max(0.0, (series[first] - series[first - 1]) * direction / dt))
        else:
            initial_speed = float(max(0.0, vehicle.get("speed", 0.0)))
        if initial_speed < 0.2:
            continue
        initial_s = float(series[first])
        if (direction > 0 and initial_s >= left) or (direction < 0 and initial_s <= right):
            # A vehicle already in the reservation corridor must clear it.
            # The caller has delayed actor_start until the core is empty.
            continue
        profile = brake_hold_speed_profile(
            times, float(times[first]), release, initial_speed,
            float(vehicle.get("desired_speed", vehicle.get("speed", initial_speed))),
            brake_duration_s=3.0, recovery_duration_s=3.2,
            decel_mps2=-4.2)
        moved = integrate_speed_profile(times, series, first, profile, direction=float(direction))
        # Don't permit an approach to continue into the core reservation while
        # the actor is waiting for its own brake profile to reach zero.
        stop_line = left if direction > 0 else right
        # Queue controlled vehicles at distinct bumper slots instead of
        # placing every lane participant on one mathematical stop line.
        queue = [(float(s_history[first, oi]), oi) for oi, other in enumerate(vehicles)
                 if oi != vi and other.get("lane") == vehicle.get("lane")
                 and other.get("direction") == direction
                 and (float(s_history[first, oi]) < event_route_s if direction < 0
                      else float(s_history[first, oi]) > event_route_s)
                 and np.isfinite(s_history[first, oi])]
        rank = 1 + sum(1 for value, _oi in queue
                       if (value > float(s_history[first, vi]) if direction > 0
                           else value < float(s_history[first, vi])))
        queue_stop = stop_line - direction * 12.0 * rank
        effective_stop = max(initial_s, queue_stop) if direction > 0 else min(initial_s, queue_stop)
        previous = initial_s
        for ti in range(first, len(times)):
            if times[ti] < release:
                proposed = min(moved[ti], effective_stop) if direction > 0 else max(moved[ti], effective_stop)
                # A stop-line projection may discard only forward progress;
                # never move a vehicle backwards to meet a newly chosen slot.
                moved[ti] = max(previous, proposed) if direction > 0 else min(previous, proposed)
            previous = float(moved[ti])
        s_history[:, vi] = moved
        vehicle["controlled"] = True
        vehicle["director_controlled"] = True
        vehicle["control_source"] = "special_event_conflict_yield"
        vehicle["affected_role"] = "conflict_zone_traffic"
        controlled_ids.append(str(vehicle["id"]))
        for ti, value in enumerate(moved):
            if not np.isfinite(value):
                continue
            point, tangent = route_pose_local(route, route_s, float(value))
            normal = np.asarray([-tangent[1], tangent[0]])
            positions[ti, vi] = point + (float(vehicle.get("offset", 0.0))) * normal
            headings[ti, vi] = tangent * direction
    # The ego has its own brake/hold/recovery path, rather than sharing a
    # background vehicle controller.
    ego_start = float(ego_brake_start_s if ego_brake_start_s is not None
                      else max(float(times[0]), float(event_start_s) - 4.5))
    ego_first = int(np.clip(np.searchsorted(times, ego_start), 0, len(times) - 1))
    ego_gap = float(event_route_s) - float(ego_s[ego_first])
    if ego_gap > 0.0 and ego_gap < 100.0:
        if ego_first > 0:
            initial = max(0.2, float((ego_s[ego_first] - ego_s[ego_first - 1]) /
                                     max(float(times[ego_first] - times[ego_first - 1]), 1e-6)))
        else:
            initial = 7.0
        ego_profile = brake_hold_speed_profile(
            times, float(times[ego_first]), ego_release, initial, initial,
            brake_duration_s=float(ego_brake_duration_s),
            recovery_duration_s=float(ego_recovery_duration_s),
            decel_mps2=float(ego_decel_mps2))
        # Keep a crawl for vehicle conflicts so ego does not appear to park at
        # every junction.  Pedestrian events pass zero and may stop fully.
        crawl_speed = float(np.clip(ego_min_speed_mps, 0.0, 3.0))
        ego_profile = np.maximum(ego_profile, crawl_speed)
        ego_s[:] = integrate_speed_profile(times, ego_s, ego_first, ego_profile)
        # Keep a conservative stand-off from the event's whole longitudinal
        # sweep. This also accounts for a parking actor that accelerates into
        # the ego lane instead of occupying one fixed intersection station.
        if ego_hold_at_stop_line:
            before_release = (times >= times[ego_first]) & (times < ego_release)
            base_stop_line = float(event_route_s) - max(2.5, float(ego_standoff_m))
            start_time = float(times[ego_first])
            previous = float(ego_s[max(0, ego_first - 1)]) if ego_first else float(ego_s[ego_first])
            for ti in np.flatnonzero(before_release):
                # Move the yield boundary forward at crawl speed. A fixed
                # stop line otherwise overrides the minimum-speed profile and
                # forces ego to stop before the conflict has cleared.
                crawl_limit = base_stop_line + (0.0 if fixed_ego_boundary else
                                               crawl_speed * max(0.0, float(times[ti]) - start_time))
                ego_s[ti] = max(previous, min(float(ego_s[ti]), crawl_limit))
                previous = float(ego_s[ti])
            if fixed_ego_boundary:
                # The unbounded integrated tail still has the progress that
                # the boundary discarded. Reintegrate from the actual release
                # state instead of jumping to that obsolete tail.
                release_index = int(np.searchsorted(times, ego_release))
                if 0 < release_index < len(times):
                    anchor = release_index - 1
                    actual_speed = max(0.0, (ego_s[anchor] - ego_s[max(0, anchor - 1)]) /
                                       max(times[anchor] - times[max(0, anchor - 1)], 1e-6))
                    recovery = speed_recovery_profile(
                        times, float(times[anchor]), actual_speed, initial,
                        decel_mps2=-0.5, brake_duration_s=0.4,
                        recovery_duration_s=ego_recovery_duration_s,
                        minimum_speed_mps=actual_speed)
                    ego_s[:] = integrate_speed_profile(times, ego_s, anchor, recovery)
                # Keep the ego behind the crossing point until the pedestrian
                # has cleared. The previous recovery integration could restore
                # the old unbounded path and carry ego through the actor.
                boundary = float(event_route_s) - max(2.5, float(ego_standoff_m))
                previous = float(ego_s[max(0, ego_first - 1)]) if ego_first else float(ego_s[ego_first])
                for ti in range(ego_first, min(len(times), release_index)):
                    ego_s[ti] = max(previous, min(float(ego_s[ti]), boundary))
                    previous = float(ego_s[ti])
        controlled_ids.append("ego")
    return s_history, ego_s, controlled_ids


def FPS_SIGN(direction: int, times: np.ndarray, index: int) -> float:
    """Sign-correct finite-difference speed for a route-coordinate actor."""
    if index <= 0:
        return float(direction) / max(float(times[1] - times[0]), 1e-6)
    dt = max(float(times[index] - times[index - 1]), 1e-6)
    return float(direction) / dt


def route_pose_local(route: np.ndarray, route_s: np.ndarray,
                     value: float) -> tuple[np.ndarray, np.ndarray]:
    value = float(np.clip(value, 0.0, route_s[-1]))
    index = min(max(int(np.searchsorted(route_s, value, side="right") - 1), 0), len(route_s) - 2)
    tangent = route[index + 1] - route[index]
    tangent /= max(float(np.linalg.norm(tangent)), 1e-9)
    return route[index] + (value - route_s[index]) * tangent, tangent
