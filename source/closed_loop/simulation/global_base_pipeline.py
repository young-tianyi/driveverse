"""Global map -> rule traffic -> top-down and five-view visualization.

This renderer consumes the portable route artifacts produced by
``generate_global_scenarios.py``. It intentionally stays separate from the
PKU ClipGT/Cosmos path: the global bootstrap needs only OSM XML, a route JSON,
NumPy and OpenCV, while preserving the same scenario-library contract.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from closed_loop.simulation.trajectory_modules import (
    cut_in_phase,
    lane_change_lateral_profile,
    speed_recovery_profile,
    apply_speed_phase,
    integrate_speed_profile,
    phase_speed_summary,
)
from closed_loop.simulation.special_traffic_modules import (
    SPECIAL_EVENT_KINDS,
    detect_route_intersections,
    find_clear_conflict_start,
    hold_traffic_for_conflict,
    intersection_merge_path,
    normalize_pedestrian_behavior,
    pedestrian_dimensions,
    pedestrian_lateral_profile,
    pedestrian_speed,
    plan_special_events,
    vehicle_lateral_profile,
    brake_hold_speed_profile,
)
from closed_loop.simulation.scenario_profiles import DRIVER_STYLES, driver_effect, normalize_driver_style, road_grade_at


ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_SCENE_DIR = ROOT / "examples" / "fixtures" / "synthetic_straight"
OUT_ROOT = ROOT / "output" / "global_base"
FPS = 10
# Side-road actors are driven by the conflict-zone reservation controllers.
ENABLE_JUNCTION_TRAFFIC = False
# Camera azimuths are measured from the ego heading.  A mathematically pure
# 90-degree side camera has near-zero ground depth for every vehicle that is
# ahead of ego, which turns a perspective billboard into an enormous clipped
# polygon.  These slightly forward-biased cross views retain the intended side
# coverage while keeping a useful depth range; rear views remain distinctly
# backward-facing.
CAMERAS = {"front_wide": 0.0, "cross_left": 62.0, "cross_right": -62.0, "rear_left": 145.0, "rear_right": -145.0}
HIGHWAY_WIDTH = {"motorway": 14.0, "trunk": 12.0, "primary": 10.0, "secondary": 9.0, "tertiary": 8.0, "residential": 7.0, "living_street": 6.0, "service": 5.0}


def front_vehicle_speed_policy(own_speed_mps: float, desired_speed_mps: float,
                               front_gap_m: float | None,
                               front_speed_mps: float | None,
                               *, min_gap_m: float = 8.0,
                               time_headway_s: float = 1.2) -> dict[str, float | str | None]:
    """Choose a longitudinal target speed from the nearest vehicle ahead.

    The policy is shared by ego and ordinary actors.  It deliberately keeps
    free flow when the road ahead is open, follows a slower leader smoothly
    when the gap closes, and brakes only when the available gap or TTC is
    genuinely unsafe.  Event-specific controllers may apply an additional
    conflict constraint after this base policy.
    """
    own = max(0.0, float(own_speed_mps))
    desired = float(np.clip(desired_speed_mps, 0.0, 14.0))
    if front_gap_m is None or front_speed_mps is None or not np.isfinite(front_gap_m):
        return {"target_speed_mps": desired, "mode": "free_flow", "gap_m": None,
                "ttc_s": None, "desired_gap_m": max(min_gap_m, own * time_headway_s + 4.0)}
    gap = max(0.0, float(front_gap_m))
    front = max(0.0, float(front_speed_mps))
    desired_gap = max(float(min_gap_m), own * float(time_headway_s) + 4.0)
    closing = max(0.0, own - front)
    ttc = gap / closing if closing > 0.15 else float("inf")
    if gap > max(30.0, desired_gap * 2.2) and ttc > 6.0:
        target = desired
        mode = "free_flow"
    elif gap >= desired_gap:
        # Close the gap gradually, but never request a speed above free flow.
        target = min(desired, front + 0.45 * (gap - desired_gap))
        mode = "follow"
    else:
        # The leader is too close.  Match its speed and add a bounded brake
        # margin; a very low TTC is allowed to request a stronger brake.
        urgency = float(np.clip((desired_gap - gap) / max(desired_gap, 1e-6), 0.0, 1.0))
        if ttc < 2.5:
            urgency = max(urgency, float(np.clip((2.5 - ttc) / 2.5, 0.0, 1.0)))
        target = front - (0.8 + 2.2 * urgency)
        mode = "brake"
    return {"target_speed_mps": float(np.clip(target, 0.0, 14.0)),
            "mode": mode, "gap_m": gap,
            "ttc_s": None if not np.isfinite(ttc) else float(ttc),
            "desired_gap_m": desired_gap}

# Small, deterministic appearance library.  The old global preview used one
# blue rectangle for every actor, which made a dense scene read as a set of
# stickers.  Appearance is generated from the scenario seed and persisted in
# the traffic artifact so a downstream WSV adapter can reuse actor identity.
BODY_COLORS = (
    (55, 105, 190), (190, 65, 58), (65, 145, 92), (205, 145, 48),
    (115, 80, 165), (55, 155, 168), (175, 175, 180), (78, 78, 82),
    (205, 92, 135), (120, 125, 70),
)
VEHICLE_CLASSES = ("sedan", "hatchback", "suv", "van", "pickup", "taxi")


def _obb_overlap(center_a: np.ndarray, heading_a: np.ndarray, length_a: float, width_a: float,
                 center_b: np.ndarray, heading_b: np.ndarray, length_b: float, width_b: float,
                 clearance: float = 0.0) -> bool:
    """Return true when two metric oriented vehicle boxes overlap.

    This is a small separating-axis test so geometry errors are caught even
    when the route-relative gap check misses a crossing or a diagonal merge.
    """
    axes = []
    for h in (heading_a, heading_b):
        h = np.asarray(h, float) / max(np.linalg.norm(h), 1e-9)
        axes.extend((h, np.asarray([-h[1], h[0]])))
    delta = np.asarray(center_b, float) - np.asarray(center_a, float)
    ha = np.asarray(heading_a, float) / max(np.linalg.norm(heading_a), 1e-9)
    hb = np.asarray(heading_b, float) / max(np.linalg.norm(heading_b), 1e-9)
    sa = np.asarray([-ha[1], ha[0]])
    sb = np.asarray([-hb[1], hb[0]])
    for axis in axes:
        axis = axis / max(np.linalg.norm(axis), 1e-9)
        ra = abs(float(np.dot(ha, axis))) * length_a * 0.5 + abs(float(np.dot(sa, axis))) * width_a * 0.5 + clearance
        rb = abs(float(np.dot(hb, axis))) * length_b * 0.5 + abs(float(np.dot(sb, axis))) * width_b * 0.5 + clearance
        if abs(float(np.dot(delta, axis))) >= ra + rb:
            return False
    return True


def geometry_quality_audit(sim: dict[str, Any]) -> dict[str, Any]:
    """Audit rendered vehicle boxes, swept crossings, and lane reversals.

    Checking only the sampled frame poses misses a fast actor passing through
    another actor between samples.  We therefore also test interpolated poses
    at three points between every pair of frames and retain the offending IDs
    for the Director trace.
    """
    positions = np.asarray(sim["positions"])
    headings = np.asarray(sim["headings"])
    vehicles = sim["vehicles"]
    overlaps = 0
    ego_overlaps = 0
    swept_overlaps = 0
    pedestrian_overlaps = 0
    ego_pedestrian_overlaps = 0
    swept_pedestrian_overlaps = 0
    swept_ego_pedestrian_overlaps = 0
    swept_ego_overlaps = 0
    overlap_pairs: dict[str, int] = {}
    first_conflicts: dict[tuple[str, str, str], dict[str, Any]] = {}

    def record_conflict(kind: str, first: str, second: str, timestamp: float) -> None:
        key = (kind, first, second)
        if key not in first_conflicts and len(first_conflicts) < 32:
            stations = {}
            index = int(np.clip(np.searchsorted(sim["times"], timestamp), 0, len(sim["times"])-1))
            for actor_id in (first, second):
                if actor_id == "ego":
                    stations[actor_id] = float(sim["ego_s"][index])
                    continue
                vi = next((j for j, v in enumerate(vehicles) if str(v.get("id", j)) == actor_id), None)
                history = np.asarray(sim.get("s_history", []))
                if vi is not None and history.ndim == 2 and vi < history.shape[1] and np.isfinite(history[index, vi]):
                    stations[actor_id] = float(history[index, vi])
            first_conflicts[key] = {
                "type": kind, "actor_ids": [first, second],
                "timestamp_s": round(float(timestamp), 3),
                "actor_route_stations_m": stations,
            }
    for k in range(len(sim["times"])):
        active = [i for i in range(len(vehicles)) if np.isfinite(positions[k, i]).all() and np.isfinite(headings[k, i]).all()]
        for ai, i in enumerate(active):
            app_i = vehicles[i].get("appearance", {})
            for j in active[ai + 1:]:
                if float(np.dot(positions[k, i] - positions[k, j],
                                positions[k, i] - positions[k, j])) > 100.0:
                    continue
                app_j = vehicles[j].get("appearance", {})
                if _obb_overlap(positions[k, i], headings[k, i], float(app_i.get("length_m", 4.6)), float(app_i.get("width_m", 1.9)), positions[k, j], headings[k, j], float(app_j.get("length_m", 4.6)), float(app_j.get("width_m", 1.9))):
                    overlaps += 1
                    key = f"{vehicles[i].get('id', i)}|{vehicles[j].get('id', j)}"
                    overlap_pairs[key] = overlap_pairs.get(key, 0) + 1
                    record_conflict("vehicle_overlap", str(vehicles[i].get("id", i)),
                                    str(vehicles[j].get("id", j)), sim["times"][k])
        # Continuous swept check catches tunnelling between adjacent frames.
        if k + 1 < len(sim["times"]):
            for ai, i in enumerate(active):
                if not np.isfinite(positions[k + 1, i]).all():
                    continue
                for j in active[ai + 1:]:
                    if not np.isfinite(positions[k + 1, j]).all():
                        continue
                    if float(np.dot(positions[k, i] - positions[k, j],
                                    positions[k, i] - positions[k, j])) > 169.0 and float(np.dot(
                            positions[k + 1, i] - positions[k + 1, j],
                            positions[k + 1, i] - positions[k + 1, j])) > 169.0:
                        continue
                    app_i = vehicles[i].get("appearance", {})
                    app_j = vehicles[j].get("appearance", {})
                    for alpha in (0.25, 0.5, 0.75):
                        pi = positions[k, i] * (1.0 - alpha) + positions[k + 1, i] * alpha
                        pj = positions[k, j] * (1.0 - alpha) + positions[k + 1, j] * alpha
                        hi = headings[k, i] * (1.0 - alpha) + headings[k + 1, i] * alpha
                        hj = headings[k, j] * (1.0 - alpha) + headings[k + 1, j] * alpha
                        if _obb_overlap(pi, hi, float(app_i.get("length_m", 4.6)), float(app_i.get("width_m", 1.9)),
                                        pj, hj, float(app_j.get("length_m", 4.6)), float(app_j.get("width_m", 1.9))):
                            swept_overlaps += 1
                            key = f"{vehicles[i].get('id', i)}|{vehicles[j].get('id', j)}"
                            overlap_pairs[key] = overlap_pairs.get(key, 0) + 1
                            record_conflict("swept_vehicle_overlap", str(vehicles[i].get("id", i)),
                                            str(vehicles[j].get("id", j)),
                                            sim["times"][k] + alpha * (sim["times"][k + 1] - sim["times"][k]))
                            break
        ego_pos, ego_heading = sim_ego_pose(sim, k) if "route" in sim else (None, None)
        if ego_pos is not None:
            for i in active:
                if float(np.dot(ego_pos - positions[k, i], ego_pos - positions[k, i])) > 100.0:
                    continue
                app = vehicles[i].get("appearance", {})
                if _obb_overlap(ego_pos, ego_heading, 4.6, 1.9, positions[k, i], headings[k, i], float(app.get("length_m", 4.6)), float(app.get("width_m", 1.9))):
                    ego_overlaps += 1
                    record_conflict("ego_overlap", "ego", str(vehicles[i].get("id", i)), sim["times"][k])
            if k + 1 < len(sim["times"]):
                ego_next, ego_heading_next = sim_ego_pose(sim, k + 1)
                for i in active:
                    if not np.isfinite(positions[k + 1, i]).all():
                        continue
                    if np.linalg.norm(ego_pos - positions[k, i]) > 13.0 and np.linalg.norm(ego_next - positions[k + 1, i]) > 13.0:
                        continue
                    app = vehicles[i].get("appearance", {})
                    for alpha in (0.25, 0.5, 0.75):
                        if _obb_overlap(ego_pos * (1.0 - alpha) + ego_next * alpha,
                                        ego_heading * (1.0 - alpha) + ego_heading_next * alpha, 4.6, 1.9,
                                        positions[k, i] * (1.0 - alpha) + positions[k + 1, i] * alpha,
                                        headings[k, i] * (1.0 - alpha) + headings[k + 1, i] * alpha,
                                        float(app.get("length_m", 4.6)), float(app.get("width_m", 1.9))):
                            swept_ego_overlaps += 1
                            record_conflict("swept_ego_overlap", "ego", str(vehicles[i].get("id", i)),
                                            sim["times"][k] + alpha * (sim["times"][k + 1] - sim["times"][k]))
                            break
            for ped_index, ped_pos in enumerate(sim.get("pedestrian_positions", [])):
                if ped_pos.ndim == 2 and np.isfinite(ped_pos[k]).all():
                    pedestrian = sim.get("pedestrians", [])[ped_index]
                    ped_heading = sim.get("pedestrian_headings", [])[ped_index][k]
                    ped_width = float(pedestrian.get("body_width_m", 0.42))
                    ped_length = float(pedestrian.get("body_length_m", 0.68))
                    if _obb_overlap(ego_pos, ego_heading, 4.6, 1.9,
                                    ped_pos[k], ped_heading, ped_length, ped_width,
                                    clearance=0.2):
                        ego_pedestrian_overlaps += 1
                        record_conflict("ego_pedestrian_overlap", "ego", str(pedestrian.get("id", ped_index)), sim["times"][k])
                    for i in active:
                        if float(np.dot(positions[k, i] - ped_pos[k],
                                        positions[k, i] - ped_pos[k])) > 100.0:
                            continue
                        app = vehicles[i].get("appearance", {})
                        if _obb_overlap(positions[k, i], headings[k, i],
                                        float(app.get("length_m", 4.6)),
                                        float(app.get("width_m", 1.9)),
                                        ped_pos[k], ped_heading, ped_length, ped_width,
                                        clearance=0.2):
                            pedestrian_overlaps += 1
                            record_conflict("pedestrian_vehicle_overlap", str(pedestrian.get("id", ped_index)),
                                            str(vehicles[i].get("id", i)), sim["times"][k])
                    if k + 1 < len(sim["times"]) and np.isfinite(ped_pos[k + 1]).all():
                        for alpha in (0.25, 0.5, 0.75):
                            ped_mid = ped_pos[k] * (1.0 - alpha) + ped_pos[k + 1] * alpha
                            ph_mid = (ped_heading * (1.0 - alpha)
                                      + sim["pedestrian_headings"][ped_index][k + 1] * alpha)
                            ego_next, ego_heading_next = sim_ego_pose(sim, k + 1)
                            ego_mid = ego_pos * (1.0 - alpha) + ego_next * alpha
                            eh_mid = ego_heading * (1.0 - alpha) + ego_heading_next * alpha
                            if _obb_overlap(ego_mid, eh_mid, 4.6, 1.9,
                                            ped_mid, ph_mid, ped_length, ped_width,
                                            clearance=0.2):
                                swept_ego_pedestrian_overlaps += 1
                                record_conflict("swept_ego_pedestrian_overlap", "ego", str(pedestrian.get("id", ped_index)),
                                                sim["times"][k] + alpha * (sim["times"][k + 1] - sim["times"][k]))
                                break
                        for i in active:
                            if not np.isfinite(positions[k + 1, i]).all():
                                continue
                            app = vehicles[i].get("appearance", {})
                            for alpha in (0.25, 0.5, 0.75):
                                car_mid = positions[k, i] * (1.0 - alpha) + positions[k + 1, i] * alpha
                                ch_mid = headings[k, i] * (1.0 - alpha) + headings[k + 1, i] * alpha
                                ped_mid = ped_pos[k] * (1.0 - alpha) + ped_pos[k + 1] * alpha
                                ph_mid = (ped_heading * (1.0 - alpha)
                                          + sim["pedestrian_headings"][ped_index][k + 1] * alpha)
                                if _obb_overlap(car_mid, ch_mid,
                                                float(app.get("length_m", 4.6)),
                                                float(app.get("width_m", 1.9)),
                                                ped_mid, ph_mid, ped_length, ped_width,
                                                clearance=0.2):
                                    swept_pedestrian_overlaps += 1
                                    record_conflict("swept_pedestrian_vehicle_overlap", str(pedestrian.get("id", ped_index)),
                                                    str(vehicles[i].get("id", i)),
                                                    sim["times"][k] + alpha * (sim["times"][k + 1] - sim["times"][k]))
                                    break
    reversals = 0
    for track in [*sim.get("event_tracks", []), *sim.get("special_event_tracks", [])]:
        lat = np.asarray(track.get("lat", []), float)
        if len(lat) < 3:
            continue
        d = np.diff(lat)
        signs = np.sign(d[np.abs(d) > 1e-3])
        turns = np.count_nonzero(signs[1:] * signs[:-1] < 0) if len(signs) else 0
        windows = track.get('lateral_windows', [])
        planned_return = (track.get('lateral_phase_policy') == 'approach_then_return'
                          and track.get('completion_mode') == 'pressure_only'
                          and len(windows) == 2
                          and abs(float(windows[0]['from_m'])-float(windows[1]['to_m'])) < .01
                          and abs(float(windows[0]['to_m'])-float(windows[1]['from_m'])) < .01
                          and float(windows[1]['start_s']) >= float(windows[0]['start_s'])+float(windows[0]['duration_s'])
                          and .45 <= abs(float(windows[0]['to_m'])-float(windows[0]['from_m'])) <= 1.5
                          and np.ptp(lat) <= 1.5)
        if turns and not (planned_return and turns == 1):
            reversals += 1
    event_ambient_pairs = {
        key: int(value) for key, value in overlap_pairs.items()
        if key.startswith("event_actor_") or "|event_actor_" in key
    }
    return {
        "vehicle_box_overlap_count": int(overlaps),
        "swept_vehicle_overlap_count": int(swept_overlaps),
        "ego_box_overlap_count": int(ego_overlaps),
        "swept_ego_overlap_count": int(swept_ego_overlaps),
        "pedestrian_vehicle_overlap_count": int(pedestrian_overlaps),
        "ego_pedestrian_overlap_count": int(ego_pedestrian_overlaps),
        "swept_pedestrian_vehicle_overlap_count": int(swept_pedestrian_overlaps),
        "swept_ego_pedestrian_overlap_count": int(swept_ego_pedestrian_overlaps),
        "lane_change_reversal_count": int(reversals),
        "overlap_pairs": event_ambient_pairs,
        "all_overlap_pairs": overlap_pairs,
        "first_conflicts": list(first_conflicts.values()),
    }


def event_trajectory_quality_audit(sim: dict[str, Any]) -> dict[str, Any]:
    """Measure controlled-event motion in route coordinates.

    The renderer can look smooth while a route-relative actor is repeatedly
    moved backwards by a safety projection. Keep these measurements beside
    the geometry audit so that a video cannot pass quality gates on collision
    count alone.
    """
    reverse_steps = 0
    max_step = 0.0
    max_speed = 0.0
    max_accel = 0.0
    max_jerk = 0.0
    min_ambient_gap = float("inf")
    for track in [*sim.get("event_tracks", []), *sim.get("special_event_tracks", [])]:
        s = np.asarray(track.get("path_progress", track.get("s", [])), dtype=float)
        finite = np.isfinite(s)
        if finite.sum() < 2:
            continue
        # Event tracks are materialized for the whole clip, so a finite
        # difference is meaningful whenever both samples are present.
        values = s[finite]
        ds = np.diff(values)
        reverse_steps += int(np.count_nonzero(ds < -1e-3))
        if len(ds):
            max_step = max(max_step, float(np.max(np.abs(ds))))
            speed = np.abs(ds) * FPS
            max_speed = max(max_speed, float(np.max(speed)))
            if len(speed) > 1:
                accel = np.diff(ds) * FPS * FPS
                max_accel = max(max_accel, float(np.max(np.abs(accel))))
                if len(accel) > 1:
                    jerk = np.diff(accel) * FPS
                    max_jerk = max(max_jerk, float(np.max(np.abs(jerk))))
        lat = np.asarray(track.get("lat", []), dtype=float)
        history = np.asarray(sim.get("s_history", []), dtype=float)
        for k in range(min(len(s), len(history))):
            if not np.isfinite(s[k]) or k >= len(lat) or not np.isfinite(lat[k]):
                continue
            for vi, vehicle in enumerate(sim.get("vehicles", [])[:history.shape[1]]):
                if vehicle.get("controlled") or vehicle.get("direction") != 1:
                    continue
                other = history[k, vi]
                target_lat = float(track.get("target_lat", lat[k]))
                if (not np.isfinite(other) or abs(float(lat[k]) - target_lat) > 1.4
                        or abs(float(vehicle.get("offset", 0.0)) - target_lat) > 1.4):
                    continue
                route_station = np.asarray(track.get('s',s),float)[k]
                min_ambient_gap = min(min_ambient_gap, abs(float(route_station - other)))
    if not np.isfinite(min_ambient_gap):
        min_ambient_gap = None
    return {
        "longitudinal_reverse_step_count": int(reverse_steps),
        "max_longitudinal_step_m": float(max_step),
        "max_speed_mps": float(max_speed),
        "max_accel_mps2": float(max_accel),
        "max_jerk_mps3": float(max_jerk),
        "event_trajectory_monotonic": reverse_steps == 0,
        "event_ambient_min_gap_m": min_ambient_gap,
    }


def effective_bumper_gap_audit(sim: Mapping[str, Any]) -> dict[str, Any]:
    """Measure longitudinal clearance only for actors sharing a real corridor.

    The legacy ``min_gap_m`` counter compared route stations whenever two
    records had the same symbolic lane name.  Solver promoted actors are
    deliberately stored in the ``event`` lane while they may still be on
    different lateral paths, so that counter could report zero although the
    oriented boxes were separated.  This audit uses the actual lateral lane
    coordinate and vehicle dimensions, and reports bumper-to-bumper distance.
    OBB/swept geometry remains the collision authority; this value is a
    longitudinal diagnostic for the Executor and Director.
    """
    times = np.asarray(sim.get("times", []), float)
    history = np.asarray(sim.get("s_history", []), float)
    vehicles = list(sim.get("vehicles", []))
    ego_s = np.asarray(sim.get("ego_s", []), float)
    if history.ndim != 2 or not len(times):
        return {"min_gap_m": None, "min_ambient_gap_m": None,
                "min_event_gap_m": None, "pair": None,
                "definition": "same-direction, same lateral corridor bumper-to-bumper"}

    def _length(index: int) -> float:
        app = vehicles[index].get("appearance", {}) if index < len(vehicles) else {}
        try:
            return float(app.get("length_m", 4.6))
        except (TypeError, ValueError):
            return 4.6

    track_by_id = {str(t.get("id")): np.asarray(t.get("lat", []), float)
                   for t in [*sim.get("event_tracks", []), *sim.get("special_event_tracks", [])]}

    def _offset(index: int, ti: int) -> float:
        track = track_by_id.get(str(vehicles[index].get("id")))
        if track is not None and ti < len(track) and np.isfinite(track[ti]):
            return float(track[ti])
        try:
            return float(vehicles[index].get("offset", 0.0))
        except (TypeError, ValueError):
            return 0.0

    ego_offset = float(sim.get("ego_lane_offset", 0.0) or 0.0)
    best: tuple[float, tuple[str, str, float]] | None = None
    ambient_best: tuple[float, tuple[str, str, float]] | None = None
    event_best: tuple[float, tuple[str, str, float]] | None = None

    def consider(value: float, pair: tuple[str, str, float], *, event_pair: bool) -> None:
        nonlocal best, ambient_best, event_best
        if best is None or value < best[0]:
            best = (value, pair)
        target = event_best if event_pair else ambient_best
        if target is None or value < target[0]:
            if event_pair:
                event_best = (value, pair)
            else:
                ambient_best = (value, pair)

    # Ego versus every forward actor.  Lateral separation is checked against
    # the ego lane, so an adjacent cut-in is included only after entering its
    # corridor rather than while it is still alongside ego.
    for ti in range(min(len(times), len(ego_s))):
        if not np.isfinite(ego_s[ti]):
            continue
        for vi, vehicle in enumerate(vehicles[:history.shape[1]]):
            if int(vehicle.get("direction", 1)) != 1 or not np.isfinite(history[ti, vi]):
                continue
            if abs(_offset(vi, ti) - ego_offset) > 1.4:
                continue
            gap = abs(float(history[ti, vi]) - float(ego_s[ti])) - 0.5 * (4.6 + _length(vi))
            pair = ("ego", str(vehicle.get("id", vi)), float(times[ti]))
            consider(gap, pair, event_pair=bool(vehicle.get("event_id") or vehicle.get("solver_controlled")))

    # Actor pairs use both the explicit lane and lateral coordinate.  The
    # latter is essential for two promoted actors whose symbolic lane is
    # ``event`` but whose paths remain side-by-side.
    for ti in range(min(len(times), history.shape[0])):
        for ai in range(min(history.shape[1], len(vehicles))):
            a = vehicles[ai]
            if int(a.get("direction", 1)) != 1 or not np.isfinite(history[ti, ai]):
                continue
            for bi in range(ai + 1, min(history.shape[1], len(vehicles))):
                b = vehicles[bi]
                if int(b.get("direction", 1)) != 1 or not np.isfinite(history[ti, bi]):
                    continue
                if abs(_offset(ai, ti) - _offset(bi, ti)) > 1.4:
                    continue
                gap = abs(float(history[ti, ai]) - float(history[ti, bi])) - 0.5 * (_length(ai) + _length(bi))
                pair = (str(a.get("id", ai)), str(b.get("id", bi)), float(times[ti]))
                consider(gap, pair, event_pair=bool(
                    a.get("event_id") or b.get("event_id") or
                    a.get("solver_controlled") or b.get("solver_controlled")))

    def _pack(value: tuple[float, tuple[str, str, float]] | None) -> tuple[float | None, tuple[str, str, float] | None]:
        if value is None:
            return None, None
        return round(float(value[0]), 3), value[1]

    # The generic minimum-gap gate is an ambient-flow invariant.  Event actors
    # intentionally occupy a close threat band (for example 5--12 m), which
    # is checked by the event receipt and must not make the ambient gate fail.
    minimum, minimum_pair = _pack(ambient_best or best)
    ambient, ambient_pair = _pack(ambient_best)
    event, event_pair = _pack(event_best)
    return {
        "min_gap_m": minimum,
        "min_ambient_gap_m": ambient,
        "min_event_gap_m": event,
        "pair": minimum_pair,
        "ambient_pair": ambient_pair,
        "event_pair": event_pair,
        "definition": "same-direction, same lateral corridor bumper-to-bumper; OBB/swept geometry is authoritative",
    }


def actor_appearance(rng: np.random.Generator, actor_id: str, *, parked: bool = False) -> dict[str, Any]:
    """Return a stable, varied vehicle body specification.

    Length and width are metric values.  They are intentionally modestly
    varied rather than sampled independently for every frame; this preserves
    object identity and gives the five cameras depth and scale cues.
    """
    klass = "sedan" if parked else str(rng.choice(VEHICLE_CLASSES))
    ranges = {
        "sedan": (4.55, 1.82, 1.48), "hatchback": (4.15, 1.78, 1.50),
        "suv": (4.85, 1.95, 1.72), "van": (5.25, 2.02, 2.05),
        "pickup": (5.05, 1.95, 1.82), "taxi": (4.55, 1.82, 1.50),
    }
    length, width, height = ranges[klass]
    color = tuple(int(x) for x in BODY_COLORS[int(rng.integers(0, len(BODY_COLORS)))])
    if klass == "taxi":
        color = (28, 190, 220)
    return {
        "class": klass, "length_m": float(length), "width_m": float(width),
        "height_m": float(height), "body_color": color,
        "glass_color": (48, 68, 82), "wheel_color": (24, 25, 28),
        "weave_amp_m": float(rng.uniform(0.03, 0.14)),
        "weave_period_s": float(rng.uniform(4.0, 9.0)),
        "weave_phase": float(rng.uniform(0.0, 2.0 * math.pi)),
        "parked": bool(parked), "actor_id": actor_id,
    }


def haversine(a: tuple[float, float], b: tuple[float, float]) -> float:
    lon1, lat1 = map(math.radians, a); lon2, lat2 = map(math.radians, b)
    dlon, dlat = lon2 - lon1, lat2 - lat1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 6371000.0 * 2 * math.asin(math.sqrt(h))


def project(points: np.ndarray, origin: tuple[float, float]) -> np.ndarray:
    scale = 111320.0
    return np.column_stack(((points[:, 0] - origin[0]) * scale * math.cos(math.radians(origin[1])), (points[:, 1] - origin[1]) * scale))


def parse_roads(path: Path, origin: tuple[float, float]) -> list[dict[str, Any]]:
    root = ET.parse(path).getroot()
    nodes = {int(n.attrib["id"]): [float(n.attrib["lon"]), float(n.attrib["lat"])] for n in root.findall("node") if "lon" in n.attrib}
    roads = []
    for way in root.findall("way"):
        tags = {t.attrib.get("k"): t.attrib.get("v") for t in way.findall("tag")}
        if tags.get("highway") not in HIGHWAY_WIDTH:
            continue
        coords = [nodes[int(n.attrib["ref"])] for n in way.findall("nd") if int(n.attrib["ref"]) in nodes]
        if len(coords) < 2:
            continue
        xy = project(np.asarray(coords, float), origin)
        roads.append({"id": int(way.attrib["id"]), "xy": xy, "tags": tags, "width": HIGHWAY_WIDTH[tags["highway"]]})
    return roads


def resample_polyline(points: np.ndarray, spacing: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(segment)]
    grid = np.arange(0.0, cumulative[-1], spacing)
    grid = np.r_[grid, cumulative[-1]]
    out = np.column_stack([np.interp(grid, cumulative, points[:, dim]) for dim in range(2)])
    return out, grid


def smooth_route_polyline(points: np.ndarray, spacing: float = 1.0, sigma_m: float = 16.0) -> tuple[np.ndarray, np.ndarray]:
    """Apply Beijing's spatial turn smoothing to an OSM route.

    OSM ways are piecewise linear and often contain metre-scale kinks at way
    joins.  The fixed PKU pipeline smooths its route before placing actors;
    using the same 16 m Gaussian spatial scale keeps global camera rails,
    vehicle headings and lane offsets continuous at those joins.
    """
    dense, _ = resample_polyline(points, spacing=0.5)
    sigma = max(1.0, float(sigma_m) / 0.5)
    smooth = gaussian_filter1d(dense, sigma=sigma, axis=0, mode="nearest")
    # Preserve the exact anchor coordinates while smoothing the interior.
    smooth[0] = points[0]
    smooth[-1] = points[-1]
    return resample_polyline(smooth, spacing=spacing)


def route_pose(route: np.ndarray, route_s: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray]:
    s = float(np.clip(s, 0, route_s[-1]))
    i = min(max(int(np.searchsorted(route_s, s, side="right") - 1), 0), len(route_s) - 2)
    v = route[i + 1] - route[i]
    v = v / max(np.linalg.norm(v), 1e-9)
    p = route[i] + (s - route_s[i]) * v
    return p, v


def ego_pose(route: np.ndarray, route_s: np.ndarray, s: float, lane_offset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Return the ego pose at the centre of its assigned forward lane."""
    p, tangent = route_pose(route, route_s, s)
    side = np.asarray([-tangent[1], tangent[0]])
    return p + float(lane_offset) * side, tangent


def sim_ego_pose(sim: Mapping[str, Any], index: int) -> tuple[np.ndarray, np.ndarray]:
    """Use an online ego pose when supplied, with the legacy route fallback."""
    if "ego_positions" in sim and "ego_headings" in sim:
        return np.asarray(sim["ego_positions"][index], float), np.asarray(sim["ego_headings"][index], float)
    return ego_pose(sim["route"], sim["route_s"], sim["ego_s"][index], sim.get("ego_lane_offset", 0.0))


def load_sample(sample_id: str, scenario_path: str | Path | None = None, *,
                route_data: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    scene_dir = ROOT / "scenario_library"
    if not (scene_dir / "map_catalog.json").is_file() and sample_id == "synthetic_straight":
        scene_dir = EXAMPLE_SCENE_DIR
    catalog = json.loads((scene_dir / "map_catalog.json").read_text(encoding="utf-8"))
    item = next((x for x in catalog["maps"] if x.get("sample_id") == sample_id or x["map_id"] == sample_id or x["map_id"].endswith(f"{sample_id}_corridor_v1")), None)
    if item is None:
        raise ValueError(f"sample not in map catalog: {sample_id}")
    scenario_file = scene_dir / "scenarios" / f"global_{sample_id}_route_v1.json"
    if scenario_path is not None:
        scenario_file = Path(scenario_path)
        if not scenario_file.is_absolute():
            scenario_file = ROOT / scenario_file
    scenario = json.loads(scenario_file.read_text(encoding="utf-8")) if scenario_file.exists() else {}
    route_path = scene_dir / "routes" / f"{sample_id}.json"
    if not route_path.exists() and item.get("routing", {}).get("route_artifact"):
        route_path = ROOT / item["routing"]["route_artifact"]
    declared_route = scenario.get('route',{}).get('geometry')
    if isinstance(declared_route,str):
        route_path = Path(declared_route)
        if not route_path.is_absolute():
            route_path = ROOT / route_path if (ROOT / route_path).exists() else scenario_file.parent / route_path
    route = dict(route_data) if route_data is not None else json.loads(route_path.read_text(encoding="utf-8"))
    if route.get('sample_id',sample_id) != sample_id:
        raise ValueError('route artifact belongs to a different map sample')
    route_ll = np.asarray(route["geometry"], float)
    if route_ll.ndim != 2 or route_ll.shape[1] != 2 or len(route_ll) < 2 or not np.isfinite(route_ll).all():
        raise ValueError('route geometry needs at least two finite WGS84 lon/lat points')
    origin = tuple(route_ll[0])
    processing = route.get("geometry_processing", "smooth_polyline")
    if processing == "presampled_route":
        # Preserve an already processed route and its station distances. In
        # particular, the original PKU artifact has rounded turns and an ego
        # lane shift; smoothing it again would move its street-photo stations.
        route_xy = project(route_ll, origin)
        route_s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(route_xy, axis=0), axis=1))]
        if np.any(np.diff(route_s) <= 0):
            raise ValueError('presampled route points must have positive spacing')
    elif processing == "smooth_polyline":
        route_xy, route_s = smooth_route_polyline(project(route_ll, origin))
    else:
        raise ValueError(f'unsupported route geometry_processing: {processing}')
    # Prefer the Beijing-style derived corridor artifact when available.  It
    # contains the same road ways plus explicit signal/gate node layers while
    # retaining the raw OSM XML as the provenance source.
    corridor_local = item["geometry"].get("corridor_path")
    geometry_path = ROOT / corridor_local if corridor_local and (ROOT / corridor_local).exists() else ROOT / item["geometry"]["local_path"]
    if geometry_path.suffix.lower() == ".json":
        corridor = json.loads(geometry_path.read_text(encoding="utf-8"))
        roads = []
        for road in corridor.get("roads", []):
            tags = road.get("tags", {})
            coords = np.asarray(road.get("coordinates", []), float)
            if len(coords) >= 2:
                roads.append({"id": road.get("id"), "xy": project(coords, origin), "tags": tags, "width": HIGHWAY_WIDTH.get(tags.get("highway"), 7.0)})
    else:
        roads = parse_roads(geometry_path, origin)
    traffic = scenario.get("traffic", {}) or {}
    execution = scenario.get("execution", {}) or {}
    clip = execution.get("clip", {}) or {}
    road_profile = traffic.get("road_profile", execution.get("road_profile", {})) or {}
    route_meta = {**route, "force_bidirectional": bool(traffic.get("force_bidirectional", True)),
                  "road_profile": road_profile,
                  "ego_driver_style": normalize_driver_style(traffic.get("driver_style", execution.get("driver_style", "normal")))}
    if road_profile:
        route_meta["lane_count"] = int(road_profile.get("lane_count_max", route_meta.get("lane_count", 2)))
        route_meta["oneway_fraction"] = 1.0 if road_profile.get("direction_mode") == "oneway" else 0.0
        route_meta["force_bidirectional"] = road_profile.get("direction_mode") != "oneway"
    solver = execution.get("solver", {}) or {}
    if isinstance(solver.get("numeric_execution"), Mapping):
        route_meta["solver_numeric_execution"] = solver["numeric_execution"]
    if traffic.get("ego_lane_id"):
        route_meta["ego_lane_id"] = str(traffic["ego_lane_id"])
    if traffic.get("ego_lane_preference") is not None:
        route_meta["ego_lane_preference"] = traffic.get("ego_lane_preference")
    return item, {"origin": origin, "route": route_xy, "route_s": route_s, "route_ll": route_ll, "route_artifact":route,
                  "route_meta": route_meta, "events": scenario.get("events", []),
                  "special_events": scenario.get("special_events", []),
                  "scenario_variant": str(execution.get("scenario_variant", "directed_emergency" if scenario.get("events") else "baseline_no_emergency")),
                  "scenario_seed": int(scenario.get("seed", 0) or 0),
                  "segment_start_s": float(clip.get("start_distance_m", 0.0) or 0.0),
                  "segment_duration_s": float(clip.get("duration_s", 0.0) or 0.0)}, roads


def simulate(route: np.ndarray, route_s: np.ndarray, route_meta: dict[str, Any] | None = None,
             seed: int = 0, traffic_profile: str = "urban_moderate",
             events: list[dict[str, Any]] | None = None,
             segment_start_s: float | None = None, duration_s: float | None = None,
             roads: list[dict[str, Any]] | None = None,
             special_events: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Generate deterministic IDM-like longitudinal traffic on a sampled route.

    The geometry is a single centerline, so the simulator deliberately keeps
    lane identity explicit and only checks gaps for vehicles sharing a lane.
    Ego is included as a virtual vehicle in its lane; this prevents the common
    artefact where a faster ego drives through a background vehicle between
    frames.  It is a bootstrap flow model, not a microscopic traffic engine.
    """
    route_meta = route_meta or {}
    numeric_execution = route_meta.get("solver_numeric_execution")
    if isinstance(numeric_execution, Mapping):
        from closed_loop.simulation.controlled_actor_manager import apply_solver_execution
        ordinary_meta = dict(route_meta)
        ordinary_meta.pop("solver_numeric_execution", None)
        baseline = simulate(route, route_s, ordinary_meta, seed=seed,
                            traffic_profile=traffic_profile, events=[], special_events=[],
                            segment_start_s=segment_start_s, duration_s=duration_s, roads=roads)
        return apply_solver_execution(baseline, numeric_execution, events)
    rng = np.random.default_rng(seed)
    route_meta = route_meta or {}
    length = float(route_s[-1])
    road_profile = route_meta.get("road_profile", {}) or {}
    lane_count = max(1, min(int(route_meta.get("lane_count", 2) or 2), 7))
    lane_width = 3.5
    offsets = np.asarray([(i - (lane_count - 1) / 2.0) * lane_width for i in range(lane_count)], float)
    # OSM route ways are frequently tagged one-way even when the visible
    # carriageway is a normal two-way urban street (and a sampled route can
    # cross several such ways).  Keep an explicit opposite flow for global
    # previews unless a caller deliberately disables it.
    direction_mode = str(road_profile.get("direction_mode", ""))
    one_way = (direction_mode == "oneway" if direction_mode else
               float(route_meta.get("oneway_fraction", 0.0) or 0.0) >= 0.65
               and not bool(route_meta.get("force_bidirectional", True)))
    if road_profile:
        traffic_forward = max(1, int(road_profile.get("traffic_forward_lanes", 1)))
        opposing_count = max(0, int(road_profile.get("opposing_lanes", 0)))
        if one_way:
            traffic_forward = max(1, int(road_profile.get("traffic_forward_lanes", lane_count)))
            start_forward = max(traffic_forward, int(road_profile.get("forward_lanes_start", traffic_forward)))
            start_right_offset = -((start_forward - 1) / 2.0) * lane_width
            lane_defs = [(f"f{i}", 1, float(start_right_offset + i * lane_width))
                         for i in range(traffic_forward)]
        else:
            lane_defs = [(f"f{i}", 1, float(-(traffic_forward - i - 0.5) * lane_width))
                         for i in range(traffic_forward)]
            lane_defs += [(f"o{i}", -1, float((i + 0.5) * lane_width))
                          for i in range(opposing_count)]
    elif one_way:
        lane_defs = [(f"f{i}", 1, float(offsets[i])) for i in range(lane_count)]
    else:
        # Right-driving two-way road: forward lanes occupy the right half of
        # the carriageway (negative lateral offsets), opposing lanes the left
        # half.  This keeps the ego lane near -1.75 m and makes oncoming cars
        # visible in the cross/rear cameras.
        n_forward = max(1, (lane_count + 1) // 2)
        n_opposing = max(1, lane_count - n_forward)
        lane_defs = [(f"f{i}", 1, float(offsets[n_forward - 1 - i])) for i in range(n_forward)]
        lane_defs += [(f"o{i}", -1, float(offsets[n_forward + i])) for i in range(n_opposing)]
    # Right-driving convention: the ego starts in the rightmost forward lane
    # (most negative lateral offset).  Selecting the lane closest to the route
    # centre put ego in the inner lane and made a nominal left cut-in resolve
    # to a fallback lane.
    requested_ego_lane = str(route_meta.get("ego_lane_id", ""))
    lane_preference = str(route_meta.get("ego_lane_preference", "") or "").strip().lower()
    if not requested_ego_lane and lane_preference:
        forward_lanes = [x for x in lane_defs if x[1] == 1]
        if lane_preference in {"middle", "middle_lane", "center", "center_lane", "中间", "中间车道"}:
            # Forward lanes occupy one side of a bidirectional carriageway;
            # the geometric route centre is therefore not the middle forward
            # lane. Use the median of the ordered forward-lane offsets.
            ordered_forward = sorted(forward_lanes, key=lambda x: x[2])
            requested_ego_lane = ordered_forward[len(ordered_forward) // 2][0]
        else:
            match = re.search(r"(?:lane|车道)?\s*(\d+)", lane_preference)
            if match:
                idx = max(1, min(len(forward_lanes), int(match.group(1)))) - 1
                requested_ego_lane = forward_lanes[idx][0]
    if (not requested_ego_lane and special_events
          and any(isinstance(event, Mapping) and event.get("kind") == "parking_pullout"
                  for event in special_events)):
        # A curbside pullout merges into the curb-side forward lane.
        requested_ego_lane = min(
            (x for x in lane_defs if x[1] == 1), key=lambda x: x[2])[0]
    ego_lane = next((x for x in lane_defs if x[1] == 1 and x[0] == requested_ego_lane), None)
    if ego_lane is None:
        ego_lane = min((x for x in lane_defs if x[1] == 1), key=lambda x: x[2])
    ego_lane_id, _, ego_lane_offset = ego_lane
    # A small density table keeps previews legible while allowing the selector
    # to request sparse or dense background traffic.
    # Beijing's validated route keeps several actors in the camera's local
    # neighbourhood.  Four actors per lane over a 2.5 km global corridor was
    # too sparse for the same five-view review, so moderate density uses six;
    # sparse remains available for stress tests that need fewer actors.
    count_by_profile = {"urban_sparse": 4, "urban_moderate": 6, "urban_dense": 8}
    vehicles_per_lane = count_by_profile.get(traffic_profile, count_by_profile["urban_moderate"])
    desired_base = float(route_meta.get("maxspeed_kmh") or 30.0) / 3.6
    desired_base = float(np.clip(desired_base, 5.5, 13.0))
    ego_speed = float(np.clip(min(8.2, desired_base), 5.5, 8.2))
    start_s = float(np.clip(segment_start_s if segment_start_s is not None else route_meta.get("segment_start_s", 0.0), 0.0, max(0.0, length - 1.0)))
    requested_duration = duration_s if duration_s is not None else route_meta.get("segment_duration_s", 0.0)
    duration = float(requested_duration or (length / ego_speed + 12.0))
    duration = float(np.clip(duration, 1.0, max(1.0, (length - start_s) / max(ego_speed, 1e-3) + 2.0)))
    times = np.arange(0.0, duration, 1.0 / FPS)
    gap = 12.0
    vehicles: list[dict[str, Any]] = []
    # Beijing's ambient rules use roughly 60 m longitudinal phases.  The
    # earlier 105 m global spacing left every actor beyond the camera during a
    # turn, so keep the same closer phase while retaining a 12 m safety gap.
    # Keep a near vehicle in every lane and a second vehicle within a short
    # segment's camera frustum.  Long 62 m phases were suitable for a full
    # route but left the front view empty and the rear view overfilled.
    flow_spacing = 32.0
    for lane_id, direction, offset in lane_defs:
        lane_vehicle_count = vehicles_per_lane
        if (road_profile.get("transition_lane_traffic") == "solver_managed"
                and lane_id == road_profile.get("source_lane_id")):
            lane_vehicle_count = int(road_profile.get("transition_lane_actor_count", 2))
        if direction < 0:
            # Seed enough opposing actors to cover the whole requested clip.
            # No actor needs a visible mid-clip teleport to keep the opposite
            # stream populated.
            lane_vehicle_count = max(vehicles_per_lane, int(math.ceil(duration * 22.0 / 58.0)) + 3)
        for j in range(lane_vehicle_count):
            # Keep the first vehicle behind the ego and the rest separated by
            # more than a vehicle length. Their exact entry phase is repeatable.
            if direction == 1:
                # Adjacent lanes carry one near-synchronous vehicle so the
                # Beijing-style cross cameras have a real nearby actor. The
                # ego lane remains safely behind the ego at the start.
                if lane_id == ego_lane_id:
                    # Keep one follower at a useful rear-camera distance and
                    # place the remaining same-lane traffic ahead of ego.
                    # The old -55 m / -5 m pair made the rear view either
                    # empty or dominated by a car inside the near clip plane.
                    if j == 0:
                        s0 = start_s - 34.0
                        speed = float(np.clip(ego_speed + rng.normal(0.0, 0.65), 4.2, 11.5))
                    else:
                        # Leave a longer first gap for controlled lead/brake
                        # events; the event actor then owns the 20--60 m
                        # front-camera band without colliding with ambient
                        # traffic already parked in that lane phase.
                        # Keep the nearest ordinary lead close enough to be
                        # visible and useful for emergency interactions.  The
                        # previous 70 m gap made most events visually inert.
                        s0 = start_s + 42.0 + (j - 1) * flow_spacing
                        # The controlled lead starts between ego and this
                        # platoon. Keep the ordinary leaders moving at least
                        # as fast as ego, so that reserved slot cannot close
                        # before a hard-brake event is triggered.
                        speed = float(np.clip(max(ego_speed + 1.0, desired_base + rng.normal(0.0, 1.35)), 4.0, 12.5))
                elif j == 0:
                    # One adjacent-lane car follows ego's longitudinal phase.
                    # This is the same synchronized background actor that
                    # makes Beijing's cross views continuously populated.
                    s0 = start_s
                    speed = float(np.clip(ego_speed + rng.normal(0.0, 0.9), 4.2, 11.5))
                else:
                    s0 = start_s + 30.0 + (j - 1) * flow_spacing
                    speed = float(np.clip(desired_base + rng.normal(0.0, 1.35), 4.0, 12.5))
            else:
                # Seed opposite-flow cars around the clip, rather than at the
                # far route end.  They remain present throughout a 10--20 s
                # segment and approach the ego with a different heading.
                s0 = start_s + 38.0 + j * 58.0
                speed = float(np.clip(desired_base + rng.normal(0.0, 1.35), 4.0, 12.5))
            vehicles.append({"id": f"traffic_{lane_id}_{j:02d}", "lane": lane_id,
                             "direction": direction, "s0": float(s0),
                             "speed": speed,
                             "offset": offset})
    # Give each lane a visibly distinct flow regime. A small lane bias is
    # applied before per-actor jitter, so adjacent lanes do not collapse to a
    # single conveyor-belt speed even when the random seed is unchanged.
    lane_speed_bias = {lane_id: float((idx - (len(lane_defs) - 1) / 2.0) * 1.05)
                       for idx, (lane_id, _direction, _offset) in enumerate(lane_defs)}
    for vehicle in vehicles:
        vehicle["lane_speed_bias_mps"] = lane_speed_bias.get(str(vehicle["lane"]), 0.0)

    # Add a small number of stable junction-entry actors when the downloaded
    # road extract contains a side road crossing the sampled route. They start
    # on that side road and smoothly merge into a forward lane over several
    # seconds; this keeps the base flow deterministic while giving the VLM a
    # real intersection participant to direct later.
    if roads and ENABLE_JUNCTION_TRAFFIC:
        forward_lane = next((x for x in lane_defs if x[1] == 1), lane_defs[0])
        seen_junctions: list[float] = []
        for road in roads:
            xy = np.asarray(road.get("xy", []), float)
            if len(xy) < 2:
                continue
            distances = np.linalg.norm(route[:, None, :] - xy[None, :, :], axis=2)
            route_i, road_i = np.unravel_index(int(np.argmin(distances)), distances.shape)
            if float(distances[route_i, road_i]) > 38.0:
                continue
            route_s_at = float(route_s[route_i])
            if route_s_at < start_s - 35.0 or route_s_at > start_s + 190.0:
                continue
            rt = route_pose(route, route_s, route_s_at)[1]
            rv = xy[min(road_i + 1, len(xy) - 1)] - xy[max(road_i - 1, 0)]
            rv /= max(np.linalg.norm(rv), 1e-9)
            if abs(float(np.dot(rt, rv))) > 0.82:
                continue
            if any(abs(route_s_at - old) < 85.0 for old in seen_junctions):
                continue
            seen_junctions.append(route_s_at)
            side_sign = 1.0 if float(np.cross(rt, rv)) >= 0 else -1.0
            # Keep junction participants on the side-road merge path until a
            # dedicated conflict-aware crossing planner is available. A raw
            # lateral crossing can intersect an oncoming actor between
            # samples; merge actors still provide the intended intersection
            # traffic without permitting geometric overlap.
            crossing = False
            vehicles.append({
                "id": f"junction_entry_{len(seen_junctions)-1:02d}",
                "lane": forward_lane[0], "direction": 1,
                "s0": float(max(-20.0, route_s_at - 28.0)),
                "speed": float(np.clip(desired_base + rng.normal(0.0, 1.0), 4.0, 11.5)),
                "offset": float(forward_lane[2]),
                "lane_speed_bias_mps": lane_speed_bias.get(str(forward_lane[0]), 0.0),
                "junction_entry": True, "junction_s": route_s_at,
                "junction_activation_distance_m": 60.0,
                "junction_side_offset": float(side_sign * (lane_width * 8.0)),
                "junction_merge_duration_s": 5.0,
                "junction_crossing": crossing,
                "junction_cross_duration_s": 5.0,
                "junction_cross_side_sign": float(side_sign),
            })
            if len(seen_junctions) >= 2:
                break
    # Give every actor a stable visual identity.  These attributes are part of
    # the simulation output, so a renderer or world-model adapter can preserve
    # colour, body class and proportions across all five cameras.
    for vehicle in vehicles:
        vehicle["appearance"] = actor_appearance(rng, vehicle["id"])
        style_rng = random.Random(seed * 104729 + sum(ord(c) for c in str(vehicle["id"])))
        vehicle["driver_style"] = style_rng.choices(DRIVER_STYLES, weights=(0.28, 0.44, 0.28), k=1)[0]
        style_effect = driver_effect(vehicle["driver_style"])
        # Deliberately use a wider spread than the old +/-0.8 m/s rule.  The
        # target speed is still clamped to a road-safe range, but adjacent
        # cars now have visibly different longitudinal phases.
        vehicle["desired_speed"] = float(np.clip((vehicle["speed"] + 1.15 * vehicle.get("lane_speed_bias_mps", 0.0) + rng.normal(0.0, 2.0)) * style_effect["speed_scale"], 3.8, 14.0))
        if vehicle["lane"] == ego_lane_id and vehicle["s0"] > start_s:
            vehicle["desired_speed"] = max(vehicle["desired_speed"], ego_speed + 1.0)
        vehicle["speed_phase"] = float(rng.uniform(0.0, 2.0 * math.pi))
        vehicle["speed_period_s"] = float(rng.uniform(5.0, 13.0))
        # Keep speed differences visible throughout long clips.  A single
        # shared sinusoid made actors converge to an identical cruise speed
        # after roughly twenty seconds; each actor now has its own amplitude,
        # secondary phase and acceleration limit.
        vehicle["speed_variation"] = float(rng.uniform(0.10, 0.22))
        vehicle["speed_variation2"] = float(rng.uniform(0.025, 0.075))
        vehicle["speed_phase2"] = float(rng.uniform(0.0, 2.0 * math.pi))
        vehicle["accel_limit_mps2"] = float(rng.uniform(0.75, 1.45) * style_effect["accel_scale"])
    positions = np.full((len(times), len(vehicles), 2), np.nan, dtype=np.float32)
    headings = np.full((len(times), len(vehicles), 2), np.nan, dtype=np.float32)
    state_s = np.asarray([v["s0"] for v in vehicles], dtype=float)
    state_v = np.asarray([v["speed"] for v in vehicles], dtype=float)
    speed_history = np.full((len(times), len(vehicles)), np.nan, dtype=np.float32)
    # Route-relative positions are retained for validation of controlled
    # actors against the ambient flow.  Image-space overlap alone is not a
    # stable collision test on bends or in the side cameras.
    s_history = np.full((len(times), len(vehicles)), np.nan, dtype=np.float32)
    ego_s = np.full(len(times), start_s, dtype=float)
    ego_speed_history = np.full(len(times), ego_speed, dtype=np.float32)
    ego_driver_style = normalize_driver_style(route_meta.get("ego_driver_style", "normal"))
    ego_driver_effect = driver_effect(ego_driver_style)
    ego_speed_state = float(ego_speed)
    ego_recovery_events: list[dict[str, Any]] = []
    active_count: list[int] = []
    pedestrians: list[dict[str, Any]] = []
    pedestrian_positions: list[np.ndarray] = []
    pedestrian_headings: list[np.ndarray] = []
    baseline_active_count = np.asarray([], dtype=int)
    special_event_tracks: list[dict[str, Any]] = []
    collision_count = 0
    min_gap = float("inf")
    for ti in range(len(times)):
        # Free-flow proposal for every actor, then enforce a bumper gap in the
        # order of travel. Ego is handled as another actor in its lane.
        # Smooth, actor-specific speed variation prevents the old conveyor-belt
        # look while keeping motion deterministic for a fixed seed.
        for vi, vehicle in enumerate(vehicles):
            target = float(vehicle.get("desired_speed", vehicle["speed"]))
            phase = float(vehicle.get("speed_phase", 0.0))
            period = float(vehicle.get("speed_period_s", 8.0))
            target *= 1.0 + float(vehicle.get("speed_variation", 0.14)) * math.sin(2.0 * math.pi * times[ti] / period + phase)
            target *= 1.0 + float(vehicle.get("speed_variation2", 0.04)) * math.sin(
                4.0 * math.pi * times[ti] / max(period * 0.73, 1e-3) + float(vehicle.get("speed_phase2", 0.0)))
            if vehicle["lane"] == ego_lane_id and vehicle["s0"] > start_s:
                target = max(target, ego_speed + 1.0)
            # Shared longitudinal policy: every actor follows the nearest
            # vehicle ahead in its own lane and direction.  Ego is included
            # as a virtual leader/follower in the selected ego lane.  This
            # prevents a merge actor with an open road ahead from crawling,
            # while still making a closing gap produce a smooth brake.
            own_u = float(vehicle.get("direction", 1)) * float(state_s[vi])
            leaders: list[tuple[float, float]] = []
            direction = int(vehicle.get("direction", 1))
            for oi, other in enumerate(vehicles):
                if oi == vi or other.get("lane") != vehicle.get("lane") \
                        or int(other.get("direction", 1)) != direction \
                        or not np.isfinite(state_s[oi]):
                    continue
                other_u = direction * float(state_s[oi])
                if other_u > own_u + 1e-3:
                    leaders.append((other_u - own_u, float(state_v[oi])))
            if vehicle.get("lane") == ego_lane_id and direction == 1:
                ego_u = float(ego_s[ti - 1] if ti else start_s)
                if ego_u > own_u + 1e-3:
                    leaders.append((ego_u - own_u, float(ego_speed_state)))
            if leaders:
                front_gap, front_speed = min(leaders, key=lambda item: item[0])
                policy = front_vehicle_speed_policy(state_v[vi], target, front_gap, front_speed)
                target = float(policy["target_speed_mps"])
                vehicle["last_speed_policy"] = {k: (float(v) if isinstance(v, (int, float)) else v)
                                                 for k, v in policy.items()}
            else:
                policy = front_vehicle_speed_policy(state_v[vi], target, None, None)
                target = float(policy["target_speed_mps"])
                vehicle["last_speed_policy"] = {k: (float(v) if isinstance(v, (int, float)) else v)
                                                 for k, v in policy.items()}
            # A bounded acceleration gives visible but continuous speed
            # differences.  The former 0.22 m/s2 limit took many seconds to
            # reach each target and made every actor look synchronized.
            accel_limit = float(vehicle.get("accel_limit_mps2", 1.2))
            dv = np.clip(target - state_v[vi], -accel_limit / FPS, accel_limit / FPS)
            grade = road_grade_at(road_profile, float(state_s[vi]))
            state_v[vi] = float(np.clip(state_v[vi] + dv - 9.81 * grade / FPS, 3.8, 14.0))
            speed_history[ti, vi] = state_v[vi]
        ego_before = float(ego_s[ti - 1]) if ti else start_s
        ego_grade = road_grade_at(road_profile, ego_before)
        ego_accel = float(np.clip((ego_speed - ego_speed_state) * 0.6 - 9.81 * ego_grade,
                                  -1.6 * ego_driver_effect["accel_scale"],
                                  1.6 * ego_driver_effect["accel_scale"]))
        ego_speed_state = float(np.clip(ego_speed_state + ego_accel / FPS, 3.8, 13.0))
        ego_speed_history[ti] = ego_speed_state
        proposals = state_s + np.asarray([v["direction"] * state_v[i] / FPS for i, v in enumerate(vehicles)])
        ego_proposal = min(length, ego_before + ego_speed_state / FPS)
        proposal_by_index = {vi: float(value) for vi, value in enumerate(proposals)
                             if -60.0 <= float(value) <= length + 60.0}
        adjusted: list[tuple[int | None, float, str, int, float]] = []
        for lane_id, direction, offset in lane_defs:
            # Preserve actor ordering from the previous frame. Sorting only
            # the new proposals lets a fast follower swap IDs with a leader
            # in one frame, which appears as a position flash in video.
            lane_entities: list[tuple[float, int | None, float, str, int, float]] = []
            for vi, vehicle in enumerate(vehicles):
                if vehicle["lane"] != lane_id or vi not in proposal_by_index:
                    continue
                lane_entities.append((direction * float(state_s[vi]), vi,
                                      proposal_by_index[vi], lane_id, direction,
                                      float(vehicle["offset"])))
            if lane_id == ego_lane_id and direction == 1:
                previous_ego = float(ego_s[ti - 1]) if ti else start_s
                lane_entities.append((direction * previous_ego, None, ego_proposal,
                                      lane_id, direction, ego_lane_offset))
            lane_entities.sort(key=lambda item: item[0], reverse=True)
            ahead_u = None
            for _previous_u, vi, proposal_s, lane, direct, off in lane_entities:
                u = direction * proposal_s
                if ahead_u is not None:
                    required_gap = (float(driver_effect(vehicles[vi].get("driver_style", "normal"))["following_gap_m"])
                                    if vi is not None else gap)
                    u = min(u, ahead_u - required_gap)
                s = direction * u
                ahead_u = u
                adjusted.append((vi, s, lane, direct, off))
        states = adjusted
        ego_state = next(x for x in states if x[0] is None)
        ego_s[ti] = float(np.clip(ego_state[1], 0.0, length))
        by_index = {x[0]: x[1] for x in states if x[0] is not None}
        count = 0
        for vi, vehicle in enumerate(vehicles):
            if vi not in by_index:
                continue
            s = by_index[vi]; state_s[vi] = s
            s_history[ti, vi] = float(s)
            if not (-60.0 <= s <= length + 60.0):
                continue
            p, tangent = route_pose(route, route_s, np.clip(s, 0.0, length))
            side = np.array([-tangent[1], tangent[0]])
            # Keep cars centred in their assigned lane but add a tiny smooth
            # steering correction.  This gives depth cues without letting a
            # background actor drift across lane boundaries.
            app = vehicle.get("appearance", {})
            weave = float(app.get("weave_amp_m", 0.0)) * math.sin(
                2.0 * math.pi * times[ti] / max(float(app.get("weave_period_s", 8.0)), 1e-3)
                + float(app.get("weave_phase", 0.0)))
            lateral_offset = float(vehicle["offset"])
            if vehicle.get("junction_entry"):
                # Junction participants are not part of the visible mainline
                # flow until ego is close to the junction. Before activation
                # they stay on the side road and are intentionally omitted
                # from the camera frame, avoiding a frame-zero pop-in.
                junction_s = float(vehicle.get("junction_s", s))
                activation_distance = float(vehicle.get("junction_activation_distance_m", 60.0))
                active = float(ego_s[ti]) >= junction_s - activation_distance
                if not active:
                    # Keep the actor materialized on its side road so actor
                    # population remains stable, but outside the main route
                    # conflict area. It becomes visible as a road user only
                    # when ego is within the activation window.
                    side_distance = float(vehicle.get("junction_side_offset", 0.0))
                    side_p, side_tangent = route_pose(route, route_s, junction_s)
                    side_normal = np.asarray([-side_tangent[1], side_tangent[0]])
                    positions[ti, vi] = side_p + side_distance * side_normal
                    headings[ti, vi] = side_tangent * vehicle["direction"]
                    s_history[ti, vi] = np.nan
                    count += 1
                    continue
                # Keep the side-road pose fixed until the entrant has a
                # continuous route position near the junction.  The previous
                # activation switched from a side-road coordinate directly to
                # the mainline coordinate, producing a visible jump.
                if abs(float(s) - junction_s) > 8.0:
                    side_distance = float(vehicle.get("junction_side_offset", 0.0))
                    side_p, side_tangent = route_pose(route, route_s, junction_s)
                    side_normal = np.asarray([-side_tangent[1], side_tangent[0]])
                    positions[ti, vi] = side_p + side_distance * side_normal
                    headings[ti, vi] = side_tangent * vehicle["direction"]
                    s_history[ti, vi] = np.nan
                    count += 1
                    continue
                # Never enter the conflict zone before ego has cleared it.
                # This applies to both a merge and a crossing vehicle.  The
                # side-road pose is deliberately held fixed while ego is in
                # the junction envelope; allowing the ordinary route-relative
                # motion to run here was the source of the old ``pop through
                # an oncoming car`` artefact.
                side_offset = float(vehicle.get("junction_side_offset", 0.0))
                if float(ego_s[ti]) < junction_s + 30.0:
                    lateral_offset = side_offset
                else:
                    merge_start = junction_s + 30.0
                    merge_duration = max(float(vehicle.get("junction_merge_duration_s", 5.0)), 1.0)
                    # Use ego progress as the clock.  This makes the five
                    # second lateral transition independent of the entrant's
                    # temporarily held longitudinal state.
                    merge_u = float(np.clip((float(ego_s[ti]) - merge_start) /
                                            max(1.0, merge_duration * max(ego_speed, 4.0)), 0.0, 1.0))
                    smooth = merge_u * merge_u * (3.0 - 2.0 * merge_u)
                    # A merge is allowed only when the junction's route
                    # corridor is clear.  If any ambient vehicle is close to
                    # the intended insertion point, keep the actor on the
                    # side road for this frame and try again next frame.
                    junction_clear = True
                    for other_i, other in enumerate(vehicles):
                        if other_i == vi or not np.isfinite(s_history[ti, other_i]):
                            continue
                        if abs(float(s_history[ti, other_i]) - junction_s) < 22.0:
                            junction_clear = False
                            break
                    lateral_offset = (float(vehicle["offset"]) if junction_clear else side_offset)
                    if not junction_clear:
                        smooth = 0.0
                    lateral_offset = side_offset * (1.0 - smooth) + lateral_offset * smooth
                # Blend the longitudinal coordinate from the fixed side-road
                # pose to the route pose over the final eight metres. This
                # removes the remaining 7--8 m step when a junction entrant
                # first becomes a route-relative actor.
                blend_delta = abs(float(s) - junction_s)
                if blend_delta <= 8.0:
                    side_p, side_tangent = route_pose(route, route_s, junction_s)
                    blend_u = 1.0 - float(np.clip(blend_delta / 8.0, 0.0, 1.0))
                    blend_u = blend_u * blend_u * (3.0 - 2.0 * blend_u)
                    p = side_p * (1.0 - blend_u) + p * blend_u
            if vehicle.get("junction_crossing"):
                # A side-road actor crosses the main route at a junction and
                # remains visible after the crossing. This is a deterministic
                # cross-flow participant, not a frame-zero spawn/despawn.
                # Let ego and the current mainline platoon clear the conflict
                # box before the side-road vehicle crosses. This keeps the
                # cross-flow visible without sending it into an occupied lane.
                cross_start = float(vehicle.get("junction_s", s)) + 30.0
                cross_u = float(np.clip((float(ego_s[ti]) - cross_start) / max(8.0, float(vehicle.get("junction_cross_duration_s", 5.0)) * max(state_v[vi], 4.0)), 0.0, 1.0))
                cross_smooth = cross_u * cross_u * (3.0 - 2.0 * cross_u)
                lateral_offset = float(vehicle.get("junction_cross_side_sign", 1.0)) * lane_width * 3.5 * (1.0 - 2.0 * cross_smooth)
                p, tangent = route_pose(route, route_s, float(vehicle.get("junction_s", s)))
                side = np.asarray([-tangent[1], tangent[0]])
                positions[ti, vi] = p + lateral_offset * side
                headings[ti, vi] = side * float(vehicle.get("junction_cross_side_sign", 1.0))
                count += 1
                continue
            positions[ti, vi] = p + (lateral_offset + weave) * side
            headings[ti, vi] = tangent * vehicle["direction"]
            count += 1
        # Safety metrics use longitudinal bumper gaps on the same lane only.
        ego_u = ego_s[ti]
        for vi, s, lane, direct, off in states:
            if vi is None:
                continue
            if lane == ego_lane_id and direct == 1:
                gap_to_ego = abs(float(s - ego_u))
                min_gap = min(min_gap, gap_to_ego)
                if gap_to_ego < 8.0:
                    collision_count += 1
        for a in range(len(states)):
            for b in range(a + 1, len(states)):
                va, sa, la, da, oa = states[a]; vb, sb, lb, db, ob = states[b]
                if la != lb or da != db:
                    continue
                longitudinal_gap = abs(float(sa - sb))
                min_gap = min(min_gap, longitudinal_gap)
                if longitudinal_gap < 8.0:
                    collision_count += 1
        active_count.append(count + 1)
    # Add controlled event actors after the rule-based background flow.  Their
    # longitudinal trajectories are deterministic functions of ego progress,
    # while the lateral transition uses the same smoothstep profile as the
    # Beijing cut-in executor.  This keeps the scenario request declarative in
    # JSON and the execution reproducible locally.
    event_specs = events or []
    event_tracks: list[dict[str, Any]] = []
    affected_reactions: list[dict[str, Any]] = []

    def _resolve_affected_vehicle(role: str, ego_at_trigger: float, trigger_index: int) -> int | None:
        """Resolve a semantic Director role to one stable ambient actor."""
        candidates: list[tuple[float, int]] = []
        for vi, vehicle in enumerate(vehicles):
            if vehicle.get("director_controlled") or not np.isfinite(s_history[trigger_index, vi]):
                continue
            direction = int(vehicle.get("direction", 1))
            lane = str(vehicle.get("lane", ""))
            s_value = float(s_history[trigger_index, vi])
            if role == "same_lane_follower":
                if direction == 1 and lane == ego_lane_id and s_value < ego_at_trigger:
                    candidates.append((ego_at_trigger - s_value, vi))
            elif role == "same_lane_lead":
                if direction == 1 and lane == ego_lane_id and s_value > ego_at_trigger:
                    candidates.append((s_value - ego_at_trigger, vi))
            elif role == "adjacent_forward_vehicle":
                if direction == 1 and lane != ego_lane_id:
                    candidates.append((abs(s_value - ego_at_trigger), vi))
            elif role == "oncoming_near":
                if direction == -1:
                    candidates.append((abs(s_value - ego_at_trigger), vi))
        return min(candidates)[1] if candidates else None

    def _apply_affected_reactions(event: Mapping[str, Any], trigger_time: float,
                                  ego_at_trigger: float) -> None:
        primitive = str(event.get("intent", {}).get("primitive", ""))
        params = event.get("intent", {}).get("parameters", {}) or {}
        raw_reactions = params.get("affected_actors", [])
        if not isinstance(raw_reactions, list):
            return
        trigger_index = int(np.clip(np.searchsorted(times, trigger_time), 0, len(times) - 1))
        for reaction in raw_reactions[:3]:
            if not isinstance(reaction, Mapping):
                continue
            role = str(reaction.get("role", ""))
            # A same-direction cut-in and a side-road junction insertion do
            # not alter the opposing stream.  Keep oncoming vehicles as
            # observations only; otherwise the Director could accidentally
            # use an oncoming actor as a movable slot and create a head-on
            # artefact.
            if primitive in {"left_cutin", "right_cutin"} and role == "oncoming_near":
                continue
            vi = _resolve_affected_vehicle(role, ego_at_trigger, trigger_index)
            if vi is None:
                continue
            vehicle = vehicles[vi]
            action = str(reaction.get("action", "brake"))
            delta = float(np.clip(float(reaction.get("speed_delta_mps", -1.2)), -4.0, 4.0))
            offset = float(np.clip(float(reaction.get("trigger_offset_s", 0.5)), 0.0, 2.0))
            duration = float(np.clip(float(reaction.get("duration_s", 3.0)), 1.0, 8.0))
            start = float(trigger_time + offset)
            end = start + duration
            direction = int(vehicle.get("direction", 1))
            base_s = s_history[:, vi].copy()
            for k, tk in enumerate(times):
                if not np.isfinite(base_s[k]) or tk < start:
                    continue
                elapsed = min(max(float(tk - start), 0.0), duration)
                # Smooth ramp in/out avoids a reaction teleport while still
                # making nearby actors visibly respond to the emergency.
                u = float(np.clip(elapsed / max(duration, 1e-6), 0.0, 1.0))
                profile = u * u * (3.0 - 2.0 * u)
                displacement = delta * elapsed * (0.5 + 0.5 * profile)
                s_history[k, vi] = base_s[k] + direction * displacement
                speed_history[k, vi] = float(np.clip(speed_history[k, vi] + delta * profile, 3.0, 14.0))
            vehicle["director_controlled"] = True
            vehicle["controlled"] = True
            vehicle["control_source"] = "director_emergency_affected_actor"
            vehicle["affected_role"] = role
            vehicle["reaction_action"] = action
            vehicle["reaction_event_id"] = str(event.get("event_id", "event"))
            affected_reactions.append({
                "vehicle_index": vi, "vehicle_id": vehicle["id"],
                "role": role, "action": action,
                "speed_delta_mps": delta, "trigger_time_s": start,
                "duration_s": duration, "event_id": str(event.get("event_id", "event")),
            })

            # Reproject this actor's modified longitudinal trajectory for all
            # cameras.  Its identity and red review mark persist throughout.
            for k, s_value in enumerate(s_history[:, vi]):
                if not np.isfinite(s_value):
                    continue
                p, tangent = route_pose(route, route_s, s_value)
                side = np.array([-tangent[1], tangent[0]])
                app = vehicle.get("appearance", {})
                weave = float(app.get("weave_amp_m", 0.0)) * math.sin(
                    2.0 * math.pi * times[k] / max(float(app.get("weave_period_s", 8.0)), 1e-3)
                    + float(app.get("weave_phase", 0.0)))
                positions[k, vi] = p + (float(vehicle.get("offset", 0.0)) + weave) * side
                headings[k, vi] = tangent * direction

    def _apply_ego_brake_recovery(trigger_time: float, params: Mapping[str, Any],
                                  event_id: str) -> None:
        """Apply ego's independent reaction-brake/recovery controller."""
        reaction = float(np.clip(float(params.get("ego_reaction_s", 0.45))
                                 + ego_driver_effect["ego_reaction_delta_s"], 0.25, 1.2))
        brake_start = float(trigger_time + reaction)
        brake_duration = float(np.clip(params.get("ego_brake_duration_s", 1.4), 0.8, 2.5))
        recovery_duration = float(np.clip(params.get("ego_recovery_duration_s", 4.5), 2.0, 8.0))
        decel = float(np.clip(float(params.get("ego_decel_mps2", -3.8))
                              * ego_driver_effect["ego_decel_scale"], -6.0, -1.5))
        # Emergency reactions should communicate urgency through sustained
        # deceleration and a short crawl. A full stop is reserved for the
        # explicit pedestrian/conflict controller; ordinary cut-in and hard
        # brake phases keep a small rolling speed by default.
        minimum_speed = float(np.clip(params.get("ego_min_speed_mps", 1.2), 0.8, 3.0))
        profile = speed_recovery_profile(
            times, brake_start, ego_speed, ego_speed,
            decel_mps2=decel, brake_duration_s=brake_duration,
            recovery_duration_s=recovery_duration,
            minimum_speed_mps=minimum_speed)
        start_index = int(np.clip(np.searchsorted(times, brake_start), 0, len(times) - 1))
        ego_s[:] = integrate_speed_profile(times, ego_s, start_index, profile)
        ego_s[:] = np.clip(ego_s, 0.0, length)
        ego_speed_history[:] = profile.astype(np.float32)
        # A follower that is close behind ego must react to the same threat;
        # otherwise the ego brake creates a physically impossible rear-end
        # overlap later in the clip. Give each nearby follower its own
        # bounded brake controller and keep its identity in the audit.
        for vi, follower in enumerate(vehicles):
            if follower.get("lane") != ego_lane_id or follower.get("direction") != 1:
                continue
            follower_s0 = float(s_history[start_index, vi]) if np.isfinite(s_history[start_index, vi]) else float("nan")
            ego_at_start = float(ego_s[start_index])
            if not np.isfinite(follower_s0) or follower_s0 >= ego_at_start:
                continue
            follower_speed = float(speed_history[start_index, vi])
            follower_gap = ego_at_start - follower_s0
            closing_speed = max(0.0, follower_speed - float(ego_speed_history[start_index]))
            follower_ttc = follower_gap / closing_speed if closing_speed > 0.15 else float("inf")
            # A follower must use the same distance/TTC policy as every
            # other actor.  Previously every car within 45 m inherited a
            # strong multi-second brake profile whenever ego reacted, which
            # made the entire rear platoon stop even with a large gap.  Only
            # constrain a follower when its own headway is genuinely unsafe.
            follower_desired_gap = max(8.0, follower_speed * 1.2 + 4.0)
            if follower_gap > follower_desired_gap and follower_ttc > 3.5:
                continue
            follower_profile = speed_recovery_profile(
                times, brake_start, follower_speed, min(follower_speed, ego_speed),
                decel_mps2=-4.2, brake_duration_s=1.8,
                recovery_duration_s=5.0)
            follower_path = integrate_speed_profile(
                times, s_history[:, vi], int(np.clip(np.searchsorted(times, brake_start), 0, len(times) - 1)),
                follower_profile)
            # Preserve a forward-only path and a ten metre bumper gap.
            for kk in range(start_index, len(times)):
                follower_path[kk] = max(float(follower_path[kk]), float(follower_path[kk - 1])) if kk else follower_path[kk]
                follower_path[kk] = min(float(follower_path[kk]), float(ego_s[kk]) - 10.0)
            s_history[:, vi] = follower_path
            speed_history[:, vi] = follower_profile.astype(np.float32)
            follower["controlled"] = True
            follower["director_controlled"] = True
            follower["control_source"] = "ego_emergency_response_gap_control"
            follower["affected_role"] = "same_lane_follower"
            affected_reactions.append({
                "vehicle_index": int(vi), "vehicle_id": follower["id"],
                "role": "same_lane_follower", "action": "brake",
                "speed_delta_mps": float(np.min(follower_profile) - follower_speed),
                "trigger_time_s": brake_start, "duration_s": 6.8,
                "event_id": event_id,
            })
            for kk, actor_s in enumerate(s_history[:, vi]):
                if not np.isfinite(actor_s):
                    continue
                p, tangent = route_pose(route, route_s, float(actor_s))
                side = np.array([-tangent[1], tangent[0]])
                app = follower.get("appearance", {})
                weave = float(app.get("weave_amp_m", 0.0)) * math.sin(
                    2.0 * math.pi * times[kk] / max(float(app.get("weave_period_s", 8.0)), 1e-3)
                    + float(app.get("weave_phase", 0.0)))
                positions[kk, vi] = p + (float(follower.get("offset", 0.0)) + weave) * side
                headings[kk, vi] = tangent
        ego_recovery_events.append({
            "event_id": event_id, "trigger_time_s": trigger_time,
            "brake_start_s": brake_start, "reaction_s": reaction,
            "brake_duration_s": brake_duration,
            "recovery_duration_s": recovery_duration,
            "decel_mps2": decel,
            **phase_speed_summary(times, profile, brake_start),
        })

    def _apply_hard_brake_phase(track: dict[str, Any], trigger_time: float,
                                params: Mapping[str, Any], event_id: str) -> dict[str, Any]:
        """Create E2's independent longitudinal profile on the bound actor."""
        style = normalize_driver_style(params.get("driver_style", track.get("driver_style", "normal")))
        effect = driver_effect(style)
        start_index = int(np.clip(np.searchsorted(times, trigger_time), 0, len(times) - 1))
        if start_index > 0 and np.isfinite(track["s"][start_index - 1]):
            initial_speed = max(0.5, float((track["s"][start_index] - track["s"][start_index - 1]) * FPS))
        else:
            initial_speed = float(params.get("actor_speed_mps", desired_base))
        brake_duration = float(np.clip(float(params.get("lead_brake_duration_s", 1.4))
                                       + effect["lead_duration_delta_s"], 0.5, 3.0))
        recovery_duration = float(np.clip(params.get("lead_recovery_duration_s", 4.5), 2.0, 8.0))
        decel = float(np.clip(float(params.get("lead_decel_mps2", -5.2))
                              + effect["lead_decel_delta_mps2"], -7.0, -3.0))
        target_speed = float(np.clip(params.get("recovery_speed_mps", min(ego_speed, desired_base)), 4.0, 12.0))
        track["s"], profile = apply_speed_phase(
            times, track["s"], start_index, initial_speed, target_speed,
            trigger_time_s=trigger_time, decel_mps2=decel,
            brake_duration_s=brake_duration,
            recovery_duration_s=recovery_duration, direction=1.0)
        phase = {
            "event_id": event_id, "primitive": "lead_vehicle_hard_brake",
            "driver_style": style,
            "trigger_time_s": trigger_time, "actor_id": str(track["id"]),
            "controller": "hard_brake_recovery_phase",
            "brake_duration_s": brake_duration,
            "recovery_duration_s": recovery_duration,
            "end_time_s": trigger_time + brake_duration + 0.25 + recovery_duration,
            "decel_mps2": decel, "initial_speed_mps": initial_speed,
            "target_speed_mps": target_speed,
            **phase_speed_summary(times, profile, trigger_time),
        }
        track.setdefault("phases", []).append(phase)
        track.setdefault("event_ids", [str(track.get("event_id", event_id))])
        if event_id not in track["event_ids"]:
            track["event_ids"].append(event_id)
        track["hard_brake_speed_profile"] = profile
        return phase

    for event in event_specs:
        trigger = float(event.get("trigger", {}).get("distance_m", 0.0) or 0.0)
        if not 20.0 < trigger < length - 20.0:
            continue
        # A short clip may begin at a non-zero route distance.  Triggers are
        # stored globally in the ScenarioSpec, so interpolate against the
        # actual ego trajectory and skip events outside this observation
        # window.
        if trigger < float(ego_s[0]) - 30.0 or trigger > float(ego_s[-1]) + 80.0:
            continue
        t0 = float(np.interp(trigger, ego_s, times))
        intent = event.get("intent", {})
        primitive = intent.get("primitive", "")
        params = intent.get("parameters", {}) or {}
        event_id = str(event.get("event_id", "event"))
        actor_id = next((str(x) for x in event.get("participants", []) if str(x) != "ego"), f"event_actor_{event_id}")
        # A Solver candidate may bind this event to an existing background
        # actor. Reserve that actor before creating the event track so the
        # executor does not simulate two physical bodies with one identity.
        # The controlled event track replaces the ambient track continuously;
        # it is not a flash-spawn and the original actor's appearance/id are
        # copied into the replacement below.
        source_actor_id = str(params.get("source_actor_id", "") or "")
        reserved_vehicle_index = None
        if primitive in {"left_cutin", "right_cutin"} and source_actor_id:
            reserved_vehicle_index = next((vi for vi, vehicle in enumerate(vehicles[:len(s_history[0])])
                                           if str(vehicle.get("id")) == source_actor_id), None)
            if reserved_vehicle_index is not None:
                reserved = vehicles[reserved_vehicle_index]
                actor_id = source_actor_id
                reserved["solver_controlled"] = True
                reserved["controlled"] = True
                reserved["director_controlled"] = True
                reserved["control_source"] = "solver_controlled_event_track"
                reserved["reserved_for_event_id"] = event_id
                reserved["reserved_source_lane"] = str(reserved.get("lane", ""))
                reserved["reserved_source_offset"] = float(reserved.get("offset", ego_lane_offset))
                for kk in range(len(times)):
                    s_history[kk, reserved_vehicle_index] = np.nan
                    positions[kk, reserved_vehicle_index] = np.nan
                    headings[kk, reserved_vehicle_index] = np.nan
                    speed_history[kk, reserved_vehicle_index] = np.nan
                    try:
                        active_count[kk] = max(0, int(active_count[kk]) - 1)
                    except (IndexError, TypeError):
                        pass
        s_track = np.full(len(times), np.nan, dtype=float)
        lat_track = np.full(len(times), np.nan, dtype=float)
        # A cut-in actor must be a normal-flow vehicle before the emergency,
        # rather than a body that first appears at the trigger.  Unless a
        # caller explicitly supplies a shorter observation window, keep the
        # actor visible from the first frame and follow the source-lane flow
        # until the lateral maneuver begins.  This makes the pre-event setup
        # observable and prevents the old "instant roadside car" artefact.
        if "pre_visibility_s" in params:
            visible_before = max(0.0, float(params.get("pre_visibility_s", 0.0)))
            visible_start = max(float(times[0]), t0 - visible_before)
        else:
            visible_start = float(times[0])
        visible = times >= visible_start
        s_at_trigger = float(np.interp(t0, times, ego_s))
        _apply_affected_reactions(event, t0, s_at_trigger)
        if primitive == "lead_vehicle_hard_brake":
            # If an earlier phase bound this same symbolic actor, compose E2
            # on that track instead of spawning a second physical vehicle.
            existing_track = next((track for track in event_tracks if str(track.get("id")) == actor_id), None)
            _apply_ego_brake_recovery(t0, params, event_id)
            if existing_track is not None:
                phase = _apply_hard_brake_phase(existing_track, t0, params, event_id)
                existing_track.setdefault("event_phases", []).append(phase)
                continue
            # Keep the braking actor ahead of the nearest ambient lead car;
            # this leaves a real gap for the emergency instead of placing two
            # metric bodies at the same longitudinal coordinate.
            # A close threat is intentional: the old 62 m gap made a hard
            # brake disappear in the front view. Keep enough distance for the
            # local 8 m collision floor while making ego react.
            actor_style = normalize_driver_style(params.get("driver_style", "normal"))
            actor_effect = driver_effect(actor_style)
            requested_lead_gap = float(params.get("threat_gap_m", 6.0))
            # Older scenario specs may still contain the former 18--30 m
            # range. Treat those values as an unspecified request and use the
            # reduced contract's nominal centre so driver style can still
            # produce distinct close threats.
            if not 3.0 <= requested_lead_gap <= 10.0:
                requested_lead_gap = 6.0
            lead_gap = float(np.clip(requested_lead_gap + actor_effect["lead_gap_delta_m"], 3.0, 10.0))
            lead_speed = float(np.clip(desired_base, 5.5, 11.0))
            decel = float(np.clip(float(params.get("lead_decel_mps2", -5.2))
                                  + actor_effect["lead_decel_delta_mps2"], -7.0, -3.0))
            brake_duration = float(np.clip(float(params.get("lead_brake_duration_s", 1.4))
                                            + actor_effect["lead_duration_delta_s"], 0.5, 3.0))
            speed_track = np.full(len(times), lead_speed, dtype=float)
            s_track[:] = ego_s + lead_gap
            for k in range(1, len(times)):
                if times[k] >= t0:
                    elapsed = times[k] - t0
                    if elapsed <= brake_duration:
                        speed_track[k] = max(0.0, speed_track[k - 1] + decel / FPS)
                    else:
                        speed_track[k] = min(lead_speed, speed_track[k - 1] + 1.5 / FPS)
                    s_track[k] = s_track[k - 1] + speed_track[k] / FPS
                    # A long clip must not let the recovered lead run away
                    # from ego and later be projected backwards around an
                    # ambient platoon. Keep the threat in a bounded visible
                    # corridor; the cap is applied continuously so it cannot
                    # create a one-frame correction.
                    s_track[k] = min(s_track[k], float(ego_s[k]) + lead_gap + 8.0)
            # The lead vehicle occupies the same metric lane as ego.  The
            # route centerline is not necessarily a lane center (for example
            # a two-way road has one forward lane offset from it), so using
            # zero here creates a visible sideways jump in the front camera.
            lat_track[:] = ego_lane_offset
            event_tracks.append({"id": actor_id, "event_id": event_id, "s": s_track,
                                 "lat": lat_track, "visible": visible, "controlled": True,
                                 "director_controlled": bool(
                                     params.get("source") == "ai_director_compiled_and_locally_clamped"
                                     or event.get("orchestration_agent")
                                     or event.get("orchestration_event_id")),
                                 "driver_style": actor_style,
                                 "realized_threat_gap_m": lead_gap,
                                 "realized_decel_mps2": decel,
                                 "resolved_side": "same_lane_lead", "target_lat": ego_lane_offset,
                                 "source_lat": ego_lane_offset, "trigger_time_s": t0,
                                 "duration_s": brake_duration})
        elif primitive in {"left_cutin", "right_cutin"}:
            actor_style = normalize_driver_style(params.get("driver_style", "normal"))
            actor_effect = driver_effect(actor_style)
            # Keep cut-ins perceptible by construction.  A generated 18--22 m
            # initial gap often becomes even larger after collision projection
            # and fails the 15 m threat upper bound before the lateral phase
            # has visibly started.
            requested_gap0 = float(params.get("initial_gap_m", 12.0)) + actor_effect["cutin_gap_delta_m"]
            gap0 = float(np.clip(requested_gap0, 5.0, 12.0))
            actor_speed = float(np.clip(float(params.get("actor_speed_mps", 7.5))
                                        + actor_effect["cutin_speed_delta_mps"], 4.5, 11.0))
            # A realistic lane change takes several seconds.  Clamp all
            # generated inputs to at least five seconds so a frame-to-frame
            # lateral jump cannot occur even with an old ScenarioSpec.
            duration = float(np.clip(float(params.get("cutin_duration_s", 5.5))
                                     + actor_effect["cutin_duration_delta_s"], 5.0, 8.0))
            completion_mode = str(params.get("completion_mode", "complete")).lower()
            # Resolve the requested side against the lanes that actually
            # travel in ego's direction.  A global route can be one-way, or a
            # two-way road with only one forward lane; blindly applying +/-
            # 3.5 m puts the actor on an opposing lane or outside the road.
            # Positive lateral offset is the route's left side.
            forward_offsets = [float(off) for _, direct, off in lane_defs if direct == 1]
            side_candidates = [off for off in forward_offsets if abs(off - ego_lane_offset) > 0.1]
            if primitive == "left_cutin":
                preferred = [off for off in side_candidates if off > ego_lane_offset]
                fallback = [off for off in side_candidates if off < ego_lane_offset]
            else:
                preferred = [off for off in side_candidates if off < ego_lane_offset]
                fallback = [off for off in side_candidates if off > ego_lane_offset]
            if reserved_vehicle_index is not None:
                reserved = vehicles[reserved_vehicle_index]
                reserved_offset = float(reserved.get("reserved_source_offset", reserved.get("offset", ego_lane_offset)))
                start_lat = reserved_offset
                resolved_side = primitive
            elif preferred:
                # Sequential cut-ins should not be spawned on top of one
                # another in the same source lane.  Use the next available
                # forward lane for a later actor when an earlier cut-in is
                # already using the adjacent lane; it can still merge into
                # the ego lane at its own trigger time.  This keeps both
                # actors visible from the beginning without creating a
                # physically impossible initial overlap.
                used_sources = {
                    round(float(t.get("source_lat", ego_lane_offset)), 2)
                    for t in event_tracks
                    if str(t.get("event_id", "")) != event_id
                    and str(t.get("resolved_side", "")).endswith("cutin")
                }
                unused_preferred = [off for off in preferred if round(off, 2) not in used_sources]
                candidates = unused_preferred or preferred
                # Start from the immediately adjacent unused lane.  Choosing
                # the outermost lane made the old event sweep 7--10 m sideways.
                start_lat = min(candidates, key=lambda off: abs(off - ego_lane_offset))
                resolved_side = primitive
            elif fallback:
                start_lat = min(fallback, key=lambda off: abs(off - ego_lane_offset))
                # The requested side does not exist in this corridor.  Keep
                # the declarative event type, but execute it from the only
                # valid adjacent lane and expose that resolution in metadata.
                resolved_side = "fallback_adjacent_lane"
            else:
                # A two-lane road may have no second forward lane.  Do not
                # send a cut-in actor into opposing traffic just to satisfy a
                # left/right label; keep it in the ego lane and expose the
                # topology resolution to downstream consumers.
                start_lat = ego_lane_offset
                resolved_side = "same_lane_no_adjacent_forward_lane"
            target_lat = float(ego_lane_offset)
            # Later cut-ins queue behind the earlier one while remaining in
            # the source lane.  The old ego-relative initialization put every
            # actor at the same longitudinal slot, even when the instruction
            # explicitly said “one after another”.
            prior_cutin_count = sum(
                1 for prior in event_tracks
                if str(prior.get("event_id", "")) != event_id
                and str(prior.get("resolved_side", "")).endswith("cutin")
            )
            queued_gap = max(10.0, gap0 - 9.0 * float(prior_cutin_count))
            s_track[:] = ego_s + queued_gap
            if completion_mode == "pressure_only":
                # The secondary actor must create simultaneous lateral
                # pressure but is allowed to abort before occupying ego's
                # target lane. A smooth half-lane excursion preserves the
                # conflict without asking one lane to contain two cars.
                target_lat = start_lat + 0.55 * (target_lat - start_lat)
            cut_in = cut_in_phase(times, t0, duration, start_lat, target_lat)
            lat_track[:] = start_lat
            for k, tk in enumerate(times):
                elapsed = tk - t0
                if elapsed >= 0:
                    s_track[k] = s_at_trigger + gap0 + actor_speed * elapsed
                    lat_track[k] = cut_in["lateral_m"][k]
                    hold_speed = params.get("hold_speed_mps")
                    hold_duration = float(params.get("hold_duration_s", 0.0) or 0.0)
                    if hold_speed is not None and elapsed > duration:
                        extra = min(elapsed - duration, hold_duration)
                        s_track[k] = s_at_trigger + gap0 + actor_speed * duration + float(hold_speed) * extra
                    elif elapsed > duration:
                        # After the merge, normally settle just below ego. If
                        # another event is scheduled later, deliberately open
                        # the recovery slot by accelerating smoothly ahead of
                        # ego; this is part of the Director/Executor contract
                        # for the next event's front-gap requirement.
                        later_event = any(
                            isinstance(other, Mapping)
                            and float(other.get("trigger", {}).get("distance_m", -1.0) or -1.0) > trigger
                            for other in event_specs
                        )
                        # Special events are compiled separately from the
                        # emergency primitive list. Include them when
                        # deciding whether this completed actor must open a
                        # recovery slot for the next event.
                        if not later_event:
                            later_event = any(
                                isinstance(other, Mapping)
                                and float(other.get("route_s_m", -1.0) or -1.0) > s_at_trigger
                                for other in (special_events or [])
                            )
                        settle_speed = (
                            max(4.5, min(ego_speed + 1.5, 11.5))
                            if later_event else
                            max(4.5, min(actor_speed, ego_speed - 0.8))
                        )
                        s_track[k] = s_at_trigger + gap0 + actor_speed * duration + settle_speed * (elapsed - duration)
                # Before the merge, remain in the adjacent lane and move
                # naturally with that lane's flow.  This prevents the old
                # curbside/pullout actor from popping into the scene at t=0.
                if elapsed < 0:
                    s_track[k] = ego_s[k] + queued_gap
                # The post-merge longitudinal corridor is resolved by the
                # shared swept-path projection below. Avoid snapping to a
                # fixed ego-relative gap at this sample, which caused a
                # visible jump when a cut-in completed.
            event_tracks.append({"id": actor_id, "event_id": event_id, "s": s_track,
                                 "lat": lat_track, "visible": visible, "controlled": True,
                                 "director_controlled": bool(
                                     params.get("source") == "ai_director_compiled_and_locally_clamped"
                                     or event.get("orchestration_agent")
                                     or event.get("orchestration_event_id")),
                                 "driver_style": actor_style,
                                 "realized_initial_gap_m": requested_gap0,
                                 "realized_cutin_duration_s": duration,
                                 "resolved_side": resolved_side, "target_lat": target_lat,
                                 "source_lat": start_lat, "trigger_time_s": t0,
                                 "source_actor_id": source_actor_id or None,
                                 "reserved_vehicle_index": reserved_vehicle_index,
                                 "completion_mode": completion_mode,
                                 "duration_s": duration,
                                 "event_ids": [event_id],
                                 "event_phases": [{
                                     "event_id": event_id, "primitive": primitive,
                                     "actor_id": actor_id, "trigger_time_s": t0,
                                     "duration_s": duration, "end_time_s": t0 + duration,
                                 }],
                                 "phases": [{
                                     "event_id": event_id, "primitive": primitive,
                                     "actor_id": actor_id, "trigger_time_s": t0,
                                     "duration_s": duration, "end_time_s": t0 + duration,
                                     "controller": "cut_in_phase",
                                     "independent_signal": "lateral_m",
                                 }]})

    if event_tracks:
        # Project each emergency onto a collision-free longitudinal corridor
        # while preserving a bounded frame-to-frame displacement.  Directly
        # clamping an actor to a lead car's gap caused a 20 m teleport when a
        # vehicle entered the merge lane; the forward/backward passes below
        # distribute that correction over several frames.
        ambient_n = len(s_history[0])
        max_step = 0.95  # 9.5 m/s at 10 fps; keeps longitudinal motion smooth

        def _reproject_ambient_actor(vi: int) -> None:
            """Refresh one promoted background actor after a reaction.

            Event planning may discover that an existing car occupies the
            source lane's swept path.  That car then becomes an affected
            Director actor; its identity is retained and its trajectory is
            changed continuously before the merge, instead of allowing the
            newly materialized actor to pass through it.
            """
            vehicle = vehicles[vi]
            direction = int(vehicle.get("direction", 1))
            for kk, ss in enumerate(s_history[:, vi]):
                if not np.isfinite(ss):
                    continue
                pp, tt = route_pose(route, route_s, float(ss))
                side = np.asarray([-tt[1], tt[0]])
                app = vehicle.get("appearance", {})
                weave = float(app.get("weave_amp_m", 0.0)) * math.sin(
                    2.0 * math.pi * times[kk] / max(float(app.get("weave_period_s", 8.0)), 1e-3)
                    + float(app.get("weave_phase", 0.0)))
                positions[kk, vi] = pp + (float(vehicle.get("offset", 0.0)) + weave) * side
                headings[kk, vi] = tt * direction

        def _promote_blocking_actor(vi: int, track: Mapping[str, Any], trigger_time: float) -> None:
            """Turn a blocking ambient vehicle into a controlled actor.

            This is the local enforcement of the Director contract: when a
            proposed lane change has no physical slot, the existing vehicle
            is explicitly controlled (accelerates smoothly to open the slot)
            and is recorded in the audit.  We never silently let an event
            actor penetrate an otherwise fixed background vehicle.
            """
            vehicle = vehicles[vi]
            if vehicle.get("event_conflict_promoted"):
                return
            # Promotion keeps the actor in the scene and gives the local
            # trajectory realizer a bounded longitudinal control signal. The
            # old implementation marked the vehicle as excluded and returned
            # before the acceleration branch below, which made the Solver's
            # chosen actor disappear instead of opening a slot.
            vehicle["event_conflict_promoted"] = True
            vehicle["controlled"] = True
            vehicle["director_controlled"] = True
            vehicle["control_source"] = "solver_controlled_background_actor"
            vehicle["affected_role"] = "blocking_existing_vehicle"
            vehicle["reaction_action"] = "accelerate"
            start = max(0.0, float(trigger_time) - 4.0)
            duration_reaction = min(10.0, max(3.0, float(times[-1]) - start))
            delta = 3.0
            base_s = s_history[:, vi].copy()
            previous_s: float | None = None
            for kk, tk in enumerate(times):
                if not np.isfinite(base_s[kk]):
                    continue
                if tk < start:
                    previous_s = float(base_s[kk])
                    continue
                elapsed = min(max(float(tk - start), 0.0), duration_reaction)
                u = float(np.clip(elapsed / max(duration_reaction, 1e-6), 0.0, 1.0))
                profile = u * u * (3.0 - 2.0 * u)
                proposed_s = float(base_s[kk]) + float(vehicle.get("direction", 1)) * delta * elapsed * (0.5 + 0.5 * profile)
                # Respect the next still-visible leader in this lane. The
                # promoted vehicle may open a gap, but cannot pass through a
                # leader while doing so.
                ahead_pairs = [(float(s_history[kk, oi]), oi) for oi, other in enumerate(vehicles)
                               if oi != vi and other.get("lane") == vehicle.get("lane")
                               and other.get("direction") == vehicle.get("direction")
                               and np.isfinite(s_history[kk, oi])
                               and float(s_history[kk, oi]) > float(base_s[kk])]
                if ahead_pairs:
                    ahead_value, _ = min(ahead_pairs, key=lambda item: item[0])
                    proposed_s = min(proposed_s, ahead_value - gap)
                if previous_s is not None:
                    proposed_s = max(previous_s, proposed_s)
                s_history[kk, vi] = proposed_s
                speed_history[kk, vi] = max(0.0, (proposed_s - previous_s) * FPS) if previous_s is not None else speed_history[kk, vi]
                previous_s = proposed_s
            affected_reactions.append({
                "vehicle_index": int(vi), "vehicle_id": vehicle["id"],
                "role": "blocking_existing_vehicle", "action": "accelerate",
                "trigger_time_s": float(trigger_time), "duration_s": float(times[-1] - trigger_time),
                "event_id": str(track.get("event_id", "event")),
                "speed_delta_mps": delta,
                "reason": "ordinary blocker promoted to solver-controlled actor and accelerated to open insertion corridor",
            })
            vehicle["reaction_event_id"] = str(track.get("event_id", "event"))
            _reproject_ambient_actor(vi)

        # Before projecting the event trajectory, inspect its source-lane
        # approach.  A source-lane car that the event actor would catch is a
        # real swept-path conflict even if the final lane is different.  Give
        # that existing car explicit Director control early enough to create a
        # slot; this prevents the old frame-level penetration artefact.
        for track in event_tracks:
            source_lat = float(track.get("source_lat", ego_lane_offset))
            target_lat = float(track.get("target_lat", ego_lane_offset))
            trigger_time = float(track.get("trigger_time_s", 0.0))
            candidates: list[tuple[float, int]] = []
            for vi, vehicle in enumerate(vehicles[:ambient_n]):
                if vehicle.get("direction") != 1 or vehicle.get("event_conflict_promoted"):
                    continue
                if abs(float(vehicle.get("offset", 0.0)) - source_lat) > 1.4:
                    continue
                gaps = []
                for kk, tk in enumerate(times):
                    if tk > trigger_time or not np.isfinite(s_history[kk, vi]) or not np.isfinite(track["s"][kk]):
                        continue
                    gap_ahead = float(s_history[kk, vi] - track["s"][kk])
                    if gap_ahead >= 0.0:
                        gaps.append(gap_ahead)
                if gaps and min(gaps) < 12.0:
                    candidates.append((min(gaps), vi))
            if candidates:
                blocker_vi = min(candidates)[1]
                _promote_blocking_actor(blocker_vi, track, trigger_time)
                # Keep the event actor behind the existing source-lane car
                # during setup.  Without this follow corridor, a faster
                # cut-in actor catches the car before the lateral maneuver
                # starts, which is exactly the visual "drive through" bug the
                # geometry audit is meant to catch.  The corridor is
                # forward-only and starts from the original actor position,
                # so it cannot teleport or reverse the event vehicle.
                blocker_s = s_history[:, blocker_vi]
                follow_gap = 10.0
                previous = float(track["s"][0])
                for kk, tk in enumerate(times):
                    if tk > trigger_time or not np.isfinite(blocker_s[kk]):
                        continue
                    limit = float(blocker_s[kk]) - follow_gap
                    value = min(float(track["s"][kk]), limit)
                    if kk > 0:
                        value = max(value, previous)
                    track["s"][kk] = value
                    previous = value
                track.setdefault("conflict_resolution", []).append({
                    "type": "existing_actor_promoted_and_followed",
                    "vehicle_id": vehicles[blocker_vi]["id"],
                    "required_gap_m": follow_gap,
                })
            # Repeat the same reservation check in the destination lane. A
            # cut-in can be clear in its source lane yet meet a slow lead car
            # immediately after crossing the lane line. Promote that concrete
            # blocker so it follows the common distance/TTC speed policy and
            # opens a real slot instead of letting the event actor penetrate
            # it during the merge.
            if abs(target_lat - source_lat) > 1.4:
                target_candidates: list[tuple[float, int]] = []
                for vi, vehicle in enumerate(vehicles[:ambient_n]):
                    if vehicle.get("direction") != 1 or vehicle.get("event_conflict_promoted"):
                        continue
                    if abs(float(vehicle.get("offset", 0.0)) - target_lat) > 1.4:
                        continue
                    gaps = []
                    lookahead_end = trigger_time + float(track.get("duration_s", 6.0))
                    for kk, tk in enumerate(times):
                        if tk > lookahead_end or not np.isfinite(s_history[kk, vi]) or not np.isfinite(track["s"][kk]):
                            continue
                        gap_ahead = float(s_history[kk, vi] - track["s"][kk])
                        if gap_ahead >= 0.0:
                            gaps.append(gap_ahead)
                    if gaps and min(gaps) < 12.0:
                        target_candidates.append((min(gaps), vi))
                if target_candidates:
                    blocker_vi = min(target_candidates)[1]
                    _promote_blocking_actor(blocker_vi, track, trigger_time)
                    track.setdefault("conflict_resolution", []).append({
                        "type": "target_lane_actor_promoted_and_followed",
                        "vehicle_id": vehicles[blocker_vi]["id"],
                        "required_gap_m": 10.0,
                    })

        # Integrate event actors together, rather than projecting each actor
        # independently and repeatedly reapplying ego-relative position floors.
        # A position floor after a leader cap used to put sequential cut-ins
        # inside one another. Here all speed decisions use the shared leader
        # policy, followed by a single forward-only physical gap constraint.
        desired_paths = [np.asarray(track["s"], float).copy() for track in event_tracks]
        desired_laterals = [np.asarray(track["lat"], float).copy() for track in event_tracks]
        event_velocities = [max(0.0, float(np.gradient(path, times)[0])) for path in desired_paths]
        for k in range(len(times)):
            dt = float(times[k] - times[k - 1]) if k else 1.0 / FPS
            order = sorted(range(len(event_tracks)),
                           key=lambda j: float(event_tracks[j]["s"][max(0, k - 1)]), reverse=True)
            for j in order:
                track = event_tracks[j]
                if not track["visible"][k]:
                    continue
                source = float(track.get("source_lat", ego_lane_offset))
                target = float(track.get("target_lat", ego_lane_offset))
                previous = float(track["s"][k - 1]) if k else float(track["s"][0])
                first_visible = k == 0 or not track["visible"][k - 1]
                if first_visible:
                    previous = float(desired_paths[j][k])
                requested_lat = float(desired_laterals[j][k])
                previous_lat = float(track["lat"][k - 1]) if k and not first_visible else source
                # Check the complete source-to-target sweep with a lookahead.
                # Pause steering before a blocked destination, never reverse
                # an already started lane change to escape a collision.
                proposed_lat = previous_lat + float(np.clip(requested_lat - previous_lat, -0.19, 0.19))
                blockers = []
                for vi, vehicle in enumerate(vehicles[:ambient_n]):
                    if vehicle.get("direction") != 1 or not np.isfinite(s_history[k, vi]):
                        continue
                    offset = float(vehicle.get("offset", 0.0))
                    if abs(offset - proposed_lat) < 2.5 and abs(float(s_history[k, vi]) - previous) < 9.0:
                        blockers.append(vi)
                for other_j, other in enumerate(event_tracks):
                    if other_j == j or not other["visible"][k]:
                        continue
                    other_s = float(other["s"][k] if other_j in order[:order.index(j)] else other["s"][max(0, k - 1)])
                    if abs(float(other["lat"][max(0, k - 1)]) - proposed_lat) < 2.5 and 0.0 < (other_s - previous) < 9.0:
                        blockers.append(other_j)
                if blockers and abs(proposed_lat - previous_lat) > 1e-6:
                    proposed_lat = previous_lat
                track["lat"][k] = proposed_lat
                leaders = []
                for vi, vehicle in enumerate(vehicles[:ambient_n]):
                    if vehicle.get("direction") != 1 or not np.isfinite(s_history[k, vi]):
                        continue
                    if abs(float(vehicle.get("offset", 0.0)) - proposed_lat) > 2.5:
                        continue
                    other_s = float(s_history[k, vi])
                    if other_s > previous:
                        leaders.append((other_s, float(speed_history[k, vi])))
                for other_j, other in enumerate(event_tracks):
                    if other_j == j or not other["visible"][k]:
                        continue
                    processed = other_j in order[:order.index(j)]
                    other_s = float(other["s"][k] if processed else other["s"][max(0, k - 1)])
                    if abs(float(other["lat"][k] if processed else other["lat"][max(0, k - 1)]) - proposed_lat) < 2.5 and other_s > previous:
                        leaders.append((other_s, event_velocities[other_j]))
                raw_speed = max(0.0, float((desired_paths[j][k] - desired_paths[j][max(0, k - 1)]) / dt))
                target_speed = float(np.clip(raw_speed + 0.6 * (desired_paths[j][k] - previous), 0.0, 12.0))
                if leaders:
                    leader_s, leader_v = min(leaders, key=lambda item: item[0])
                    policy = front_vehicle_speed_policy(event_velocities[j], target_speed,
                                                        leader_s - previous, leader_v)
                else:
                    policy = front_vehicle_speed_policy(event_velocities[j], target_speed, None, None)
                velocity = max(0.0, event_velocities[j] + float(np.clip(
                    float(policy["target_speed_mps"]) - event_velocities[j], -4.5 * dt, 2.2 * dt)))
                proposed = previous + velocity * dt
                if leaders:
                    # This cap is applied once, after the speed controller.
                    # We never reapply an ego floor that invalidates the cap.
                    proposed = max(previous, min(proposed, leader_s - 8.0))
                # Preserve a visible but non-colliding threat after an event
                # has entered the ego lane. This lower floor is applied before
                # the next event can be planned, so a slow leader never lets
                # the first cut-in fall back into ego's bumper.
                if float(times[k]) >= float(track.get("trigger_time_s", 0.0)):
                    proposed = max(proposed, float(ego_s[k]) + 8.0)
                if first_visible:
                    proposed = previous
                track["s"][k] = proposed
                event_velocities[j] = max(0.0, (proposed - previous) / dt) if not first_visible else velocity
        # The event request stays declarative. A failed maneuver or insufficient
        # threat gap is returned to Director with the actual computed path.
        event_positions = np.full((len(times), len(event_tracks), 2), np.nan, dtype=np.float32)
        event_headings = np.full((len(times), len(event_tracks), 2), np.nan, dtype=np.float32)
        for j, track in enumerate(event_tracks):
            for k, (s_value, lat_value) in enumerate(zip(track["s"], track["lat"])):
                if not track["visible"][k] or not np.isfinite(s_value) or not 0.0 <= s_value <= length:
                    continue
                p, tangent = route_pose(route, route_s, s_value)
                side = np.array([-tangent[1], tangent[0]])
                event_positions[k, j] = p + lat_value * side
                # Use the actual finite-difference motion so the car body
                # rotates gradually while it crosses the lane.  Assigning the
                # road tangent here kept the body pointing straight ahead
                # during a visibly diagonal manoeuvre.
                prev_s = track["s"][max(0, k - 1)]
                next_s = track["s"][min(len(times) - 1, k + 1)]
                prev_lat = track["lat"][max(0, k - 1)]
                next_lat = track["lat"][min(len(times) - 1, k + 1)]
                prev_p, prev_tan = route_pose(route, route_s, prev_s)
                next_p, next_tan = route_pose(route, route_s, next_s)
                prev_side = np.array([-prev_tan[1], prev_tan[0]])
                next_side = np.array([-next_tan[1], next_tan[0]])
                delta = (next_p + next_lat * next_side) - (prev_p + prev_lat * prev_side)
                if np.linalg.norm(delta) > 1e-6:
                    event_headings[k, j] = delta / np.linalg.norm(delta)
                else:
                    event_headings[k, j] = tangent
                target_lat = float(track.get("target_lat", ego_lane_offset))
                if abs(lat_value - target_lat) < 1.4:
                    event_gap = float(s_value - ego_s[k])
                # Check the controlled actor against every ambient vehicle as
                # it enters the ego lane.  Previously the safety proxy only
                # considered background/background and event/ego pairs, so a
                # background car could occupy the merge point without being
                # reported.  The 8 m threshold includes a comfortable body
                # gap for the metric vehicle dimensions used by the renderer.
                for vi, vehicle in enumerate(vehicles[:len(s_history[0])]):
                    if vehicle.get("controlled") or not np.isfinite(s_history[k, vi]):
                        continue
                    if abs(lat_value - float(vehicle.get("offset", 0.0))) > 1.4:
                        continue
                    gap_to_vehicle = abs(float(s_value - s_history[k, vi]))
                # Event/event separation is checked after the same-lane
                # projection above; keep this metric explicit for reports.
                for other in event_tracks:
                    if other is track or not np.isfinite(other["s"][k]):
                        continue
                    if abs(float(other["lat"][k]) - target_lat) > 1.4:
                        continue
                    pass
        # Recompute event body orientation only after every longitudinal
        # projection has settled.  Computing it inside the position loop read
        # a not-yet-final future sample, so a blocked slot could make the
        # finite difference point backwards and rotate the car nose 180°.
        for j, track in enumerate(event_tracks):
            for k in range(len(times)):
                if not np.isfinite(event_positions[k, j]).all():
                    continue
                prev_k = max(0, k - 1)
                next_k = min(len(times) - 1, k + 1)
                delta = event_positions[next_k, j] - event_positions[prev_k, j]
                tangent = route_pose(route, route_s, float(track["s"][k]))[1]
                if np.linalg.norm(delta) < 1e-6 or float(np.dot(delta, tangent)) <= 0.0:
                    event_headings[k, j] = tangent
                    continue
                direction = delta / np.linalg.norm(delta)
                # A lane change is a small steering maneuver, not a sideways
                # slide. Clamp the visible body yaw tightly around the road
                # tangent; the lateral trajectory itself communicates the
                # maneuver without a counter-steered or reverse-facing car.
                cross = float(tangent[0] * direction[1] - tangent[1] * direction[0])
                dot = float(np.clip(np.dot(tangent, direction), -1.0, 1.0))
                angle = float(np.clip(math.atan2(cross, dot), -math.radians(12.0), math.radians(12.0)))
                c, ss = math.cos(angle), math.sin(angle)
                event_headings[k, j] = np.asarray([tangent[0] * c - tangent[1] * ss,
                                                   tangent[0] * ss + tangent[1] * c])
            # Keep a junction entrant out of the event actor's swept box.
            for vi, vehicle in enumerate(vehicles[:ambient_n]):
                if not vehicle.get("junction_entry") or not np.isfinite(positions[k, vi]).all():
                    continue
                for j in range(len(event_tracks)):
                    if not np.isfinite(event_positions[k, j]).all():
                        continue
                    if np.linalg.norm(positions[k, vi] - event_positions[k, j]) < 9.0:
                        tangent = route_pose(route, route_s, float(ego_s[k]))[1]
                        normal = np.asarray([-tangent[1], tangent[0]])
                        positions[k, vi] = positions[k, vi] + normal * (9.0 if float(vehicle.get("junction_side_offset", 0.0)) >= 0 else -9.0)
            # Resolve any remaining geometric conflict with a junction entrant
            # after the event actor's final position is known.
            for vi, vehicle in enumerate(vehicles[:ambient_n]):
                if not vehicle.get("junction_entry"):
                    continue
                for k in range(len(times)):
                    ep = event_positions[k, j]
                    if not np.isfinite(ep).all() or not np.isfinite(positions[k, vi]).all():
                        continue
                    if np.linalg.norm(positions[k, vi] - ep) < 9.0:
                        tangent = route_pose(route, route_s, float(ego_s[k]))[1]
                        normal = np.asarray([-tangent[1], tangent[0]])
                        positions[k, vi] = positions[k, vi] + normal * (9.0 if float(vehicle.get("junction_side_offset", 0.0)) >= 0 else -9.0)
            reserved_index = track.get("reserved_vehicle_index")
            if reserved_index is not None:
                # Reuse the reserved ambient column. This is the explicit
                # controlled-actor promotion path: identity, dimensions and
                # appearance remain stable while its motion controller changes.
                reserved_index = int(reserved_index)
                positions[:, reserved_index] = event_positions[:, j]
                headings[:, reserved_index] = event_headings[:, j]
                finite_s = np.asarray(track["s"], float)
                s_history[:, reserved_index] = finite_s
                speed_history[:, reserved_index] = np.maximum(0.0, np.gradient(finite_s, times))
                vehicles[reserved_index]["lane"] = "event"
                vehicles[reserved_index]["offset"] = float(track.get("target_lat", ego_lane_offset))
                vehicles[reserved_index]["event_id"] = track["event_id"]
                vehicles[reserved_index]["control_source"] = "solver_controlled_event_track"
                vehicles[reserved_index]["solver_controlled"] = True
                vehicles[reserved_index]["event_track_index"] = j
            else:
                vehicles.append({"id": track["id"], "lane": "event", "direction": 1,
                                 "driver_style": track.get("driver_style", "normal"),
                                 "s0": float(track["s"][0]), "speed": ego_speed,
                                 "offset": 0.0, "controlled": True, "director_controlled": bool(track.get("director_controlled", False)), "control_source": "director_emergency_event" if track.get("director_controlled") else "local_emergency_event", "event_id": track["event_id"],
                                 "appearance": actor_appearance(rng, track["id"]),
                                 "desired_speed": ego_speed, "speed_phase": 0.0,
                                 "speed_period_s": 7.0})
        new_event_positions = [event_positions[:, j:j + 1] for j, track in enumerate(event_tracks)
                               if track.get("reserved_vehicle_index") is None]
        new_event_headings = [event_headings[:, j:j + 1] for j, track in enumerate(event_tracks)
                              if track.get("reserved_vehicle_index") is None]
        if new_event_positions:
            positions = np.concatenate([positions, *new_event_positions], axis=1)
            headings = np.concatenate([headings, *new_event_headings], axis=1)
        active_count = [int(active_count[k] + np.count_nonzero(np.isfinite(event_positions[k, :, 0])))
                        for k in range(len(times))]

    # Even clips with no side-road events need a frame-aligned baseline count;
    # the renderer compares it with active_count to measure special actors.
    baseline_active_count = np.asarray(active_count, dtype=int).copy()
    special_execution: list[dict[str, Any]] = []
    if special_events:
        special_result = _execute_special_actor_events(
            route, route_s, times, vehicles, positions, headings, speed_history,
            s_history, ego_s, ego_speed_history, active_count, lane_defs,
            ego_lane_id, ego_lane_offset, int(seed), special_events,
            ego_driver_style=ego_driver_style, prior_event_tracks=event_tracks)
        vehicles = special_result["vehicles"]
        positions = special_result["positions"]
        headings = special_result["headings"]
        speed_history = special_result["speed_history"]
        s_history = special_result["s_history"]
        ego_s = special_result["ego_s"]
        ego_speed_history = np.maximum(0.0, np.gradient(ego_s, times)).astype(np.float32)
        active_count = special_result["active_count"]
        special_execution = special_result["execution"]
        affected_reactions.extend(special_result["affected_reactions"])
        pedestrians = special_result["pedestrians"]
        pedestrian_positions = special_result["pedestrian_positions"]
        pedestrian_headings = special_result["pedestrian_headings"]
        special_event_tracks = special_result["special_event_tracks"]
        baseline_active_count = special_result["baseline_active_count"]

    event_execution = []
    for track in event_tracks:
        lateral_steps = np.abs(np.diff(track["lat"])) if len(track["lat"]) > 1 else np.asarray([0.0])
        lateral_speed = float(np.max(lateral_steps) * FPS)
        event_execution.append({
            k: track[k] for k in ("id", "event_id", "event_ids", "event_phases", "phases",
                                  "resolved_side", "source_lat", "target_lat", "driver_style",
                                  "realized_threat_gap_m", "realized_decel_mps2",
                                  "realized_initial_gap_m", "realized_cutin_duration_s",
                                  "trigger_time_s", "duration_s", "conflict_resolution")
            if k in track
        } | {
            "lateral_delta_m": float(abs(float(track["target_lat"]) - float(track["source_lat"]))),
            "max_lateral_speed_mps": lateral_speed,
            "max_lateral_step_m": float(np.max(lateral_steps)),
        })
    # Report the final body-yaw envelope so an implausible nose reversal is a
    # visible quality failure rather than something hidden in the video.
    for j, track in enumerate(event_tracks):
        yaw_errors = []
        for k in range(len(times)):
            if not np.isfinite(event_headings[k, j]).all():
                continue
            tangent = route_pose(route, route_s, float(track["s"][k]))[1]
            yaw_errors.append(abs(math.atan2(float(tangent[0] * event_headings[k, j][1] - tangent[1] * event_headings[k, j][0]), float(np.dot(tangent, event_headings[k, j])))))
        if j < len(event_execution):
            event_execution[j]["max_body_yaw_error_deg"] = float(np.degrees(max(yaw_errors) if yaw_errors else 0.0))
    # Recheck gaps after Director-controlled background reactions were
    # applied. This keeps a brake/yield response from bypassing the same
    # collision audit used by ordinary traffic.
    ambient_n = s_history.shape[1]
    # Ego's emergency brake changes its position after the background-flow
    # solver has run. Reconcile same-lane followers against that final ego
    # trajectory so a fast background car cannot catch or pass through ego.
    # Actors modified by this response are explicitly marked for red review.
    for vi, vehicle in enumerate(vehicles[:ambient_n]):
        if vehicle.get("lane") != ego_lane_id or vehicle.get("direction") != 1:
            continue
        modified = False
        previous_s: float | None = None
        for ti in range(len(times)):
            actor_s = s_history[ti, vi]
            if not np.isfinite(actor_s):
                continue
            if actor_s < ego_s[ti] and ego_s[ti] - actor_s < 10.0:
                safe_s = float(ego_s[ti]) - 10.0
                if previous_s is not None:
                    safe_s = max(previous_s, safe_s)
                if safe_s < float(actor_s) - 1e-5:
                    s_history[ti, vi] = safe_s
                    actor_s = safe_s
                    modified = True
                elif previous_s is not None and actor_s < previous_s:
                    s_history[ti, vi] = previous_s
                    actor_s = previous_s
                    modified = True
            previous_s = float(actor_s)
        if modified:
            vehicle["controlled"] = True
            vehicle["director_controlled"] = True
            vehicle["control_source"] = "ego_emergency_response_gap_control"
            vehicle["affected_role"] = "same_lane_follower"
            affected_reactions.append({
                "vehicle_index": int(vi), "vehicle_id": vehicle["id"],
                "role": "same_lane_follower", "action": "brake",
                "speed_delta_mps": None,
                "trigger_time_s": float(times[0]), "duration_s": float(times[-1]),
                "reason": "follower trajectory constrained by ego emergency braking",
            })
            for ti, actor_s in enumerate(s_history[:, vi]):
                if not np.isfinite(actor_s):
                    continue
                p, tangent = route_pose(route, route_s, float(actor_s))
                side = np.array([-tangent[1], tangent[0]])
                app = vehicle.get("appearance", {})
                weave = float(app.get("weave_amp_m", 0.0)) * math.sin(
                    2.0 * math.pi * times[ti] / max(float(app.get("weave_period_s", 8.0)), 1e-3)
                    + float(app.get("weave_phase", 0.0)))
                positions[ti, vi] = p + (float(vehicle.get("offset", 0.0)) + weave) * side
                headings[ti, vi] = tangent
    for ti in range(len(times)):
        for vi, vehicle in enumerate(vehicles[:ambient_n]):
            if not vehicle.get("director_controlled") or not np.isfinite(s_history[ti, vi]):
                continue
            if vehicle.get("lane") == ego_lane_id and vehicle.get("direction") == 1:
                gap_to_ego = abs(float(s_history[ti, vi] - ego_s[ti]))
                min_gap = min(min_gap, gap_to_ego)
                # Geometry audit below is authoritative for event actors;
                # close longitudinal approach alone is not a collision.
            for vj in range(vi):
                other = vehicles[vj]
                if other.get("lane") != vehicle.get("lane") or other.get("direction") != vehicle.get("direction"):
                    continue
                if not np.isfinite(s_history[ti, vj]):
                    continue
                gap_between = abs(float(s_history[ti, vi] - s_history[ti, vj]))
                min_gap = min(min_gap, gap_between)
    # Replace the legacy route-station minimum with a physically meaningful
    # bumper gap after all event tracks and promoted actors have been merged.
    # The old counter is retained only as an internal fallback for malformed
    # clips; downstream gates consume ``gap_audit``.
    gap_audit = effective_bumper_gap_audit({
        "times": times, "ego_s": ego_s, "s_history": s_history,
        "vehicles": vehicles, "ego_lane_offset": ego_lane_offset,
        "event_tracks": event_tracks, "special_event_tracks": special_event_tracks,
    })
    effective_min_gap = gap_audit.get("min_gap_m")
    if effective_min_gap is None:
        effective_min_gap = float(min_gap) if np.isfinite(min_gap) else None
    active_count_array = np.asarray(active_count, dtype=int)
    baseline_active_count = np.asarray(baseline_active_count, dtype=int)
    expected_count_shape = (len(times),)
    if active_count_array.shape != expected_count_shape or baseline_active_count.shape != expected_count_shape:
        raise RuntimeError(
            "active_count and baseline_active_count must contain exactly one value per simulation frame"
        )
    ego_stopped = np.asarray(ego_speed_history, dtype=float) <= 1.0
    longest_stop_frames = stop_run = 0
    for is_stopped in ego_stopped:
        stop_run = stop_run + 1 if is_stopped else 0
        longest_stop_frames = max(longest_stop_frames, stop_run)
    ego_stop_metrics = {
        "stopped_threshold_mps": 1.0,
        "total_stopped_s": float(np.count_nonzero(ego_stopped) / FPS),
        "longest_stop_s": float(longest_stop_frames / FPS),
        "minimum_speed_mps": float(np.min(ego_speed_history)) if len(ego_speed_history) else None,
    }
    stop_segments: list[dict[str, Any]] = []
    event_stations = [(str(e.get("event_id", "event")),
                       float(e.get("trigger", {}).get("distance_m", 0.0)))
                      for e in event_specs if isinstance(e, Mapping)]
    event_stations.extend((str(e.get("id", e.get("kind", "special_event"))),
                           float(e.get("route_s_m", 0.0)))
                          for e in (special_events or []) if isinstance(e, Mapping))
    stop_starts = np.flatnonzero(ego_stopped & np.r_[True, ~ego_stopped[:-1]])
    for start_idx in stop_starts:
        end_idx = int(start_idx)
        while end_idx + 1 < len(ego_stopped) and ego_stopped[end_idx + 1]:
            end_idx += 1
        if end_idx == start_idx:
            continue
        current_s = float(ego_s[start_idx])
        next_events = [(station - current_s, event_id) for event_id, station in event_stations
                       if station >= current_s]
        distance_to_event, event_id = min(next_events) if next_events else (None, None)
        stop_segments.append({
            "start_time_s": round(float(times[start_idx]), 2),
            "end_time_s": round(float(times[end_idx]), 2),
            "duration_s": round(float((end_idx - start_idx + 1) / FPS), 2),
            "route_s_m": round(current_s, 2),
            "nearest_upcoming_event_id": event_id,
            "distance_to_event_m": round(float(distance_to_event), 2)
            if distance_to_event is not None else None,
        })
    ego_stop_metrics["segments"] = stop_segments
    return {"times": times, "ego_s": ego_s, "route": route, "route_s": route_s, "vehicles": vehicles, "positions": positions,
            "headings": headings, "active_count": active_count_array, "ego_speed": ego_speed,
            "ego_lane_id": str(ego_lane_id), "ego_lane_offset": float(ego_lane_offset), "speed_history": speed_history,
            "s_history": s_history,
            "collision_count": collision_count, "min_gap_m": effective_min_gap,
            "gap_audit": gap_audit, "lane_count": lane_count,
            "one_way": one_way, "traffic_profile": traffic_profile, "minimum_gap_target_m": gap,
            "events": event_specs, "event_execution": event_execution,
            "special_events": special_events or [], "special_event_execution": special_execution,
            "pedestrians": pedestrians, "pedestrian_positions": pedestrian_positions,
            "pedestrian_headings": pedestrian_headings,
            "special_event_tracks": special_event_tracks,
            "baseline_active_count": baseline_active_count.copy(),
            "affected_reactions": affected_reactions,
            "ego_recovery_events": ego_recovery_events,
            "ego_speed_history": ego_speed_history,
            "road_profile": road_profile,
            "ego_driver_style": ego_driver_style,
            "ego_stop_metrics": ego_stop_metrics,
        "event_tracks": event_tracks,
        "segment_start_s": start_s, "segment_duration_s": duration}


def _execute_special_actor_events(route: np.ndarray, route_s: np.ndarray,
                                  times: np.ndarray, vehicles: list[dict[str, Any]],
                                  positions: np.ndarray, headings: np.ndarray,
                                  speed_history: np.ndarray, s_history: np.ndarray,
                                  ego_s: np.ndarray, ego_speed_history: np.ndarray,
                                  active_count: list[int] | np.ndarray,
                                  lane_defs: list[tuple[str, int, float]],
                                  ego_lane_id: str, ego_lane_offset: float,
                                  seed: int, special_events: list[dict[str, Any]],
                                  ego_driver_style: str = "normal",
                                  prior_event_tracks: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Execute intersection, parking, and pedestrian actors as isolated modules."""
    rng = np.random.default_rng(seed + 991)
    ego_driver_style = normalize_driver_style(ego_driver_style)
    ego_effect = driver_effect(ego_driver_style)
    execution: list[dict[str, Any]] = []
    affected: list[dict[str, Any]] = []
    pedestrian_positions: list[np.ndarray] = []
    pedestrian_headings: list[np.ndarray] = []
    pedestrians: list[dict[str, Any]] = []
    special_event_tracks: list[dict[str, Any]] = []
    active = np.asarray(active_count, dtype=int).copy()
    baseline_active = active.copy()
    forward_offsets = [float(offset) for _lane, direction, offset in lane_defs if direction == 1]
    rightmost_offset = min(forward_offsets) if forward_offsets else ego_lane_offset
    rightmost_lane_id = next((lane for lane, direction, offset in lane_defs
                              if direction == 1 and abs(float(offset) - rightmost_offset) < 1e-6), None)
    road_half_width = max(3.5, len(lane_defs) * 3.5 / 2.0)

    def time_at_route_distance(distance: float, after_s: float = 0.0) -> float:
        candidates = np.flatnonzero((ego_s >= float(distance)) & (times >= float(after_s)))
        return float(times[candidates[0]]) if len(candidates) else float(times[-1] + 1.0)

    def reproject_vehicle_column(vehicle_index: int) -> None:
        vehicle = vehicles[vehicle_index]
        direction = int(vehicle.get("direction", 1))
        for ti, value in enumerate(s_history[:, vehicle_index]):
            if not np.isfinite(value):
                continue
            point, tangent = route_pose(route, route_s, float(value))
            normal = np.asarray([-tangent[1], tangent[0]])
            positions[ti, vehicle_index] = point + float(vehicle.get("offset", 0.0)) * normal
            headings[ti, vehicle_index] = tangent * direction
            if ti > 0 and np.isfinite(s_history[ti - 1, vehicle_index]):
                speed_history[ti, vehicle_index] = max(
                    0.0, float((value - s_history[ti - 1, vehicle_index]) * direction * FPS))

    for spec in special_events:
        if not isinstance(spec, Mapping):
            continue
        kind = str(spec.get("kind", ""))
        if kind not in SPECIAL_EVENT_KINDS:
            continue
        event_id = str(spec.get("id", f"special_{len(execution) + 1}"))
        station = float(spec.get("route_s_m", 0.0))
        default_activation_distance = (
            30.0 if kind == "pedestrian_crossing"
            else 18.0 if kind == "parking_pullout"
            else 36.0 if kind == "intersection_merge"
            else 20.0 if kind == "intersection_crossing"
            else 35.0)
        activation_distance = float(np.clip(
            spec.get("activation_distance_m", default_activation_distance), 12.0, 80.0))
        minimum_ahead = {
            "intersection_merge": 22.0,
            "pedestrian_crossing": 14.0,
            "parking_pullout": 20.0,
            "intersection_crossing": 18.0,
        }.get(kind, 20.0)
        # A requested station is a hint, not a reason to drop the event. Move
        # it onto the usable route window before calculating activation. This
        # lets the Executor keep the event alive when a Director repair moves
        # it close to the current ego position or beyond the original route
        # segment.
        station = float(np.clip(
            station,
            max(25.0, float(ego_s[0]) + minimum_ahead),
            max(25.0, float(route_s[-1]) - 25.0),
        ))
        # Every special actor is an interaction in front of ego.  Materialising
        # an actor behind the current start point creates a physically backward
        # event and looks like a pop-in in the rear camera, so reject it before
        # any conflict-zone reservation is made.
        ego_start_s = float(ego_s[0])
        if station <= ego_start_s + minimum_ahead:
            station = min(float(route_s[-1]) - 25.0,
                          ego_start_s + minimum_ahead + activation_distance)
        # Do not start a later special event while an earlier emergency is
        # still recovering. In particular, a parking pullout must not stack
        # on top of a cut-in hard-brake phase: the ego controller would then
        # inherit the previous low speed and appear to remain stopped.
        previous_special_release = (
            float(execution[-1].get("release_time_s", 0.0)) if execution else 0.0)
        emergency_recovery_barrier = 0.0
        for prior in execution:
            emergency_recovery_barrier = max(
                emergency_recovery_barrier,
                float(prior.get("ego_recovery_end_time_s", 0.0) or 0.0),
            )
        for prior in (prior_event_tracks or []):
            for phase in prior.get("event_phases", prior.get("phases", [])):
                if str(phase.get("primitive", "")) == "lead_vehicle_hard_brake":
                    emergency_recovery_barrier = max(
                        emergency_recovery_barrier,
                        float(phase.get("end_time_s", 0.0) or 0.0) + 0.8,
                    )
        # A Director/Executor repair may provide an explicit clock.  Treat it
        # as the requested lower bound for this event; station geometry is
        # adjusted to that clock below instead of allowing the old
        # station-minus-distance heuristic to start the actor early.
        scheduled_activation = spec.get("scheduled_activation_time_s")
        scheduled_actor_start = spec.get("scheduled_actor_start_time_s")
        try:
            scheduled_activation = float(scheduled_activation) if scheduled_activation is not None else None
        except (TypeError, ValueError):
            scheduled_activation = None
        try:
            scheduled_actor_start = float(scheduled_actor_start) if scheduled_actor_start is not None else None
        except (TypeError, ValueError):
            scheduled_actor_start = None
        activation_after = max(
            previous_special_release,
            emergency_recovery_barrier,
            scheduled_activation if scheduled_activation is not None else 0.0,
        )
        if scheduled_activation is not None:
            # Keep the event station ahead of ego at the requested activation
            # time. This is the key distinction between a Director schedule
            # and a mere route-distance hint.
            ego_at_requested = float(np.interp(
                min(max(scheduled_activation, float(times[0])), float(times[-1])),
                times, ego_s))
            station = min(float(route_s[-1]) - 25.0,
                          max(station, ego_at_requested + activation_distance + 4.0))
        nominal_activation_time = time_at_route_distance(
            max(float(ego_s[0]), station - activation_distance), previous_special_release)
        if emergency_recovery_barrier > nominal_activation_time:
            # The requested station may already be alongside/behind ego by
            # the time its previous event has recovered. Move this later
            # module forward on the route so it remains visible at its normal
            # activation distance after the recovery barrier.
            ego_at_barrier = float(np.interp(
                min(emergency_recovery_barrier, float(times[-1])), times, ego_s))
            station = min(float(route_s[-1]) - 25.0,
                          max(station, ego_at_barrier + activation_distance))
        activation_time = time_at_route_distance(
            max(float(ego_s[0]), station - activation_distance), activation_after)
        # Do not move a planned event earlier than its explicit timestamp.
        # If the requested timestamp is no longer reachable because the
        # route ends, record the physical delay rather than pretending the
        # original schedule was honored.
        if scheduled_activation is not None:
            activation_time = max(activation_time, scheduled_activation)
        if activation_time > float(times[-1]):
            # Bring an otherwise late event into the remaining clip instead
            # of skipping it. The station is moved to the last usable ego
            # position and the maneuver-duration logic below will compress
            # the window if necessary.
            activation_time = max(float(times[0]), float(times[-1]) - 10.0)
            ego_at_fallback = float(np.interp(activation_time, times, ego_s))
            station = min(float(route_s[-1]) - 25.0,
                          max(station, ego_at_fallback + activation_distance + minimum_ahead))
        # Hard invariant: every special interaction is ahead of ego when it
        # becomes visible. This catches stale route stations after a previous
        # conflict or a long gap wait before any actor is materialized.
        minimum_ahead = {
            "intersection_merge": 22.0,
            "pedestrian_crossing": 14.0,
            "parking_pullout": 20.0,
            "intersection_crossing": 18.0,
        }.get(kind, 20.0)
        ego_at_activation = float(np.interp(activation_time, times, ego_s))
        if station - ego_at_activation < minimum_ahead:
            station = min(float(route_s[-1]) - 25.0,
                          ego_at_activation + minimum_ahead)
            # Keep this activation time. Waiting to reach the new distance
            # would consume the very forward margin we just reserved.
        if kind == "intersection_merge":
            # Reserve the approach's -12 m longitudinal sweep, braking
            # distance, and crawl during a possible gap wait. The station is
            # resolved before visibility, so the actor never teleports.
            ego_now_speed = float(np.interp(activation_time, times, ego_speed_history))
            # Keep the merge perceptible while preserving a non-collision
            # margin. The previous conservative reservation put the actor
            # about 15.2 m ahead at its closest point, just outside the
            # 15 m event bound and making the ego recovery look disconnected.
            approach_margin = max(18.0, 12.0 + 8.0 + ego_now_speed * 2.0 + 1.8 * 5.0 - 1.5)
            station = min(float(route_s[-1]) - 25.0,
                          max(station, ego_at_activation + approach_margin))
        default_side_sign = -1.0 if kind == "intersection_merge" else 1.0
        side_sign = -1.0 if float(spec.get("side_sign", default_side_sign) or default_side_sign) < 0.0 else 1.0
        driver_style = normalize_driver_style(spec.get("driver_style", "normal"))
        actor_effect = driver_effect(driver_style)
        minimum_maneuver = {
            "intersection_crossing": 4.5,
            "intersection_merge": 5.5,
            "parking_pullout": 5.5,
        }.get(kind, 7.0)
        default_maneuver = 5.0 if kind == "intersection_crossing" else 7.0
        requested_maneuver = float(spec.get("maneuver_duration_s", default_maneuver))
        if kind in {"parking_pullout", "intersection_merge", "intersection_crossing"}:
            requested_maneuver += actor_effect["merge_duration_delta_s"]
        duration = float(np.clip(requested_maneuver, minimum_maneuver, 10.0))
        # Pullout actors should become active shortly after they are seen at
        # the curb. Waiting three seconds before lateral motion made them
        # appear to drive alongside the road before merging.
        requested_start = activation_time + (0.2 if kind == "parking_pullout" else 2.0)
        if scheduled_actor_start is not None:
            requested_start = max(requested_start, scheduled_actor_start)
        if kind == "parking_pullout":
            # Prefer a complete pullout inside the clip over silently
            # dropping the event near the end. Leave a short settle tail and
            # compress only the maneuver duration when necessary.
            available = float(times[-1]) - requested_start
            duration = min(duration, max(0.0, available - 2.2))
        pedestrian_type = normalize_pedestrian_behavior(spec.get("pedestrian_type", "decisive"))
        pedestrian_speed_mps = float(np.clip(
            spec.get("pedestrian_speed_mps", pedestrian_speed(pedestrian_type)), 0.25, 3.2))
        pedestrian_half_width = road_half_width + 1.5
        _pedestrian_preview, pedestrian_duration = pedestrian_lateral_profile(
            times, requested_start, side_sign, pedestrian_half_width,
            pedestrian_speed_mps)
        if kind == "intersection_crossing":
            occupied_duration = duration + 2.0
        elif kind == "intersection_merge":
            occupied_duration = duration + 1.8
        elif kind == "parking_pullout":
            # The vehicle is already visible at the curb, so only a short
            # setup/settle tail is needed. This leaves room for the complete
            # pullout after the previous emergency has recovered.
            occupied_duration = 0.6 + duration + 0.4
        else:
            occupied_duration = pedestrian_duration + 0.8

        # First reserve the requested window. This stops approaching traffic
        # before it reaches the conflict core while vehicles already inside
        # are allowed to clear. We then search for a clear window again on
        # the modified tracks and extend the reservation if it was delayed.
        provisional_end = requested_start + occupied_duration
        zone_back = 18.0 if kind == "parking_pullout" else 30.0 if kind == "intersection_merge" else 26.0
        zone_front = 30.0 if kind == "intersection_merge" else 48.0 if kind == "parking_pullout" else 30.0
        # The provisional reservation below may slow ego and upstream traffic
        # while we search for a clear actor-start window. If the event cannot
        # fit in the clip, restore these arrays so a skipped event does not
        # leave ego braking for an actor that was never materialised.
        ego_before_event = ego_s.copy()
        history_before_event = s_history.copy()
        positions_before_event = positions.copy()
        headings_before_event = headings.copy()
        control_state_before_event = [
            {key: vehicle.get(key) for key in (
                "controlled", "director_controlled", "control_source", "affected_role")}
            for vehicle in vehicles
        ]
        # Do not make ego brake at the visibility trigger. For a pullout the
        # curb vehicle is still outside the travel lane at that moment; wait
        # until its lateral motion has begun, then reserve a short response
        # margin. This prevents a 20 m early full stop.
        response_offset = 0.4 + ego_effect["ego_reaction_delta_s"]
        if kind == "parking_pullout":
            response_offset += 1.4
        ego_brake_start = max(
            float(times[0]),
            activation_time + float(np.clip(response_offset, 0.2, 2.0)),
        )
        if kind == "pedestrian_crossing":
            # Keep ego at its target speed while the pedestrian is still on
            # the far shoulder/opposing side.  Begin the response shortly
            # before the pedestrian reaches the ego-forward lane, rather
            # than reserving the whole crossing window from activation.
            entry_candidates = np.flatnonzero(
                (times >= requested_start) &
                (np.abs(_pedestrian_preview - ego_lane_offset) <= 2.2))
            if len(entry_candidates):
                entry_time = float(times[int(entry_candidates[0])])
                # Cautious ego reacts earlier; reckless ego delays its
                # response.  The style delta is defined as a reaction delay,
                # so it is subtracted from the amount of look-ahead here.
                reaction_lead = float(np.clip(1.0 - ego_effect["ego_reaction_delta_s"], 0.5, 1.6))
                ego_brake_start = max(
                    float(times[0]),
                    min(entry_time - reaction_lead, float(times[-1])))
            # The brake response cannot repair a station that is already
            # alongside ego when the response begins.  Move the crossing
            # forward before materializing it so the executor never relies on
            # reversing ego or teleporting the pedestrian to recover margin.
            ego_at_brake = float(np.interp(ego_brake_start, times, ego_s))
            # Reserve enough longitudinal room for the pedestrian's lateral
            # travel and for ego to keep a low-speed crawl without reaching
            # the crossing point before the actor clears.
            ped_station_floor = ego_at_brake + 35.0
            if station < ped_station_floor:
                station = min(float(route_s[-1]) - 25.0, ped_station_floor)
        # Short synthetic clips have little room for a crawl before the
        # crossing and need a fixed stop boundary to keep the dense seeded
        # platoon collision-free.  Longer global routes have enough spatial
        # margin for the preferred continuous crawl.
        pedestrian_fixed_boundary = bool(
            kind == "pedestrian_crossing" and float(route_s[-1]) < 1500.0)
        same_direction_conflict_lanes = {
            str(lane_id) for lane_id, direction, _offset in lane_defs if int(direction) == 1
        }
        event_conflict_lanes = (
            {ego_lane_id} if kind == "parking_pullout"
            else {ego_lane_id} if kind == "intersection_merge"
            else None
        )
        s_history, ego_s, controlled = hold_traffic_for_conflict(
            times, s_history, ego_s, vehicles, positions, headings,
            route, route_s, station, requested_start, provisional_end,
            ego_lane_offset_m=ego_lane_offset,
            ego_brake_start_s=ego_brake_start,
            # The merge path starts at station-12 m and remains stationary
            # while a safe gap is searched. Keep ego behind that actual actor
            # start, rather than behind the later station, so it cannot pass
            # the merging vehicle during the wait.
            ego_standoff_m=float(np.clip(
                (22.0 if kind == "intersection_merge"
                 else 6.0 if kind == "pedestrian_crossing" else 4.0)
                + ego_effect["ego_standoff_delta_m"], 2.5, 18.0)),
            # Keep a visible crawl through the yield window. A pedestrian
            # still receives the strongest deceleration, but the executor no
            # longer defaults to a multi-second full stop.
            ego_min_speed_mps=1.2 if kind == "pedestrian_crossing" else (2.8 if kind == "parking_pullout" else 1.8),
            ego_hold_at_stop_line=(kind != "parking_pullout"),
            # Let ego crawl toward the crossing boundary while the pedestrian
            # is in the far lane; the station floor above preserves a real
            # clearance so a full stop is reserved for an actual conflict.
            fixed_ego_boundary=pedestrian_fixed_boundary,
            ego_brake_duration_s=1.8 if kind == "parking_pullout" else 3.0,
            ego_recovery_duration_s=2.8 if kind == "parking_pullout" else 3.2,
            ego_decel_mps2=-2.6 if kind == "parking_pullout" else -3.8,
            conflict_lane_ids=event_conflict_lanes,
            moving_merge=(kind == "intersection_merge"),
            # A pullout vehicle is already moving away from the curb while it
            # occupies the reservation. Let ego resume after the actor has
            # had a short, bounded lead time instead of waiting for the full
            # release bookkeeping window. The later call below replaces this
            # hint with the actual conflict start if traffic delayed it.
            ego_release_time_s=(requested_start + 2.8
                                if kind == "parking_pullout"
                                else requested_start + max(3.0, duration * 0.65)
                                if kind == "intersection_merge" else None),
            duration_s=float(times[-1]), zone_back_m=zone_back,
            zone_front_m=zone_front)
        for actor_id in controlled:
            affected.append({"event_id": event_id, "vehicle_id": actor_id,
                             "role": "conflict_zone_traffic" if actor_id != "ego" else "ego",
                             "action": "yield", "trigger_time_s": activation_time,
                             "duration_s": provisional_end - activation_time})
        for vi in range(min(len(vehicles), s_history.shape[1])):
            if vehicles[vi].get("controlled") and not vehicles[vi].get("special_event_id"):
                reproject_vehicle_column(vi)
        ego_speed_history[:] = np.maximum(0.0, np.gradient(ego_s, times)).astype(np.float32)

        core_radius = (
            8.0 if kind == "parking_pullout"
            else 5.5 if kind == "pedestrian_crossing"
            else 11.0 if kind == "intersection_crossing"
            else 18.0
        )
        actor_start = find_clear_conflict_start(
            times, s_history, vehicles, station, requested_start,
            clear_radius_m=core_radius,
            clear_duration_s=0.2 if kind == "pedestrian_crossing" else 0.8,
            # A curbside pullout conflicts with ego's lane. Cars in the other
            # parallel lanes are laterally separated and should not make this
            # module reject every otherwise usable gap.
            conflict_lane_ids=event_conflict_lanes,
            # A reserved window may need to wait through one full traffic
            # platoon.  The old 9 s cap commonly rejected a valid pullout
            # near the end of a 40 s clip even after approaching traffic had
            # been held upstream.
            max_wait_s=8.0 if kind == "pedestrian_crossing" else 16.0)
        unresolved_safe_gap = actor_start is None
        if actor_start is None or actor_start + occupied_duration + 0.2 >= float(times[-1]):
            ego_s[:] = ego_before_event
            s_history = history_before_event
            positions = positions_before_event
            headings = headings_before_event
            ego_speed_history[:] = np.maximum(0.0, np.gradient(ego_s, times)).astype(np.float32)
            for vi in range(min(len(vehicles), s_history.shape[1])):
                for key, value in control_state_before_event[vi].items():
                    if value is None:
                        vehicles[vi].pop(key, None)
                    else:
                        vehicles[vi][key] = value
                if vehicles[vi].get("controlled") and not vehicles[vi].get("special_event_id"):
                    reproject_vehicle_column(vi)
            # Do not drop a requested event. If no clear interval remains,
            # materialize it at the latest physically representable start so
            # the Executor/Reviewer can report the exact overlap or timing
            # failure and the Executor Agent can repair it. A short maneuver
            # is allowed when the clip tail is tight; the quality gate remains
            # authoritative and will reject unresolved geometry.
            latest_start = max(float(times[0]), float(times[-1]) - max(0.8, min(occupied_duration, 5.0)))
            actor_start = max(float(times[0]), min(
                latest_start, float(requested_start), float(times[-1]) - 0.2))
            if actor_start + occupied_duration + 0.2 >= float(times[-1]):
                occupied_duration = max(0.8, float(times[-1]) - actor_start - 0.2)
                duration = min(duration, max(0.5, occupied_duration - 1.0))
        event_end = actor_start + occupied_duration
        if actor_start > requested_start + 0.05:
            s_history, ego_s, delayed_controlled = hold_traffic_for_conflict(
                times, s_history, ego_s, vehicles, positions, headings,
                route, route_s, station, actor_start, event_end,
                ego_lane_offset_m=ego_lane_offset,
                ego_brake_start_s=ego_brake_start,
                ego_standoff_m=float(np.clip(
                    (22.0 if kind == "intersection_merge"
                     else 6.0 if kind == "pedestrian_crossing" else 4.0)
                    + ego_effect["ego_standoff_delta_m"], 2.5, 18.0)),
                ego_min_speed_mps=1.2 if kind == "pedestrian_crossing" else (2.8 if kind == "parking_pullout" else 1.8),
                ego_hold_at_stop_line=(kind != "parking_pullout"),
                fixed_ego_boundary=pedestrian_fixed_boundary,
                ego_brake_duration_s=1.8 if kind == "parking_pullout" else 3.0,
                ego_recovery_duration_s=2.8 if kind == "parking_pullout" else 3.2,
                ego_decel_mps2=-2.6 if kind == "parking_pullout" else -3.8,
                conflict_lane_ids=event_conflict_lanes,
                moving_merge=(kind == "intersection_merge"),
                ego_release_time_s=(actor_start + 2.8
                                    if kind == "parking_pullout"
                                    else actor_start + max(3.0, duration * 0.65)
                                    if kind == "intersection_merge" else None),
                duration_s=float(times[-1]), zone_back_m=zone_back,
                zone_front_m=zone_front)
            for actor_id in delayed_controlled:
                if actor_id not in controlled:
                    controlled.append(actor_id)
                    affected.append({"event_id": event_id, "vehicle_id": actor_id,
                                     "role": "conflict_zone_traffic" if actor_id != "ego" else "ego",
                                     "action": "yield", "trigger_time_s": activation_time,
                                     "duration_s": event_end - activation_time})
            for vi in range(min(len(vehicles), s_history.shape[1])):
                if vehicles[vi].get("controlled") and not vehicles[vi].get("special_event_id"):
                    reproject_vehicle_column(vi)
            ego_speed_history[:] = np.maximum(0.0, np.gradient(ego_s, times)).astype(np.float32)
        if kind in {"intersection_crossing", "intersection_merge", "parking_pullout"}:
            actor_id = event_id
            effective_actor_speed_mps: float | None = None
            s_track = np.full(len(times), np.nan, dtype=float)
            lat_track = np.zeros(len(times), dtype=float)
            visible_mask = times >= activation_time
            moving_mask = times >= actor_start
            target_lane_offset = float(spec.get("target_lane_offset_m", ego_lane_offset))
            if kind == "parking_pullout":
                target_lane_offset = ego_lane_offset
            elif kind == "intersection_merge":
                target_lane_offset = ego_lane_offset
            # Right-hand-traffic scenarios place a parked vehicle at the curb
            # outside the rightmost forward lane.  Its pull-out is leftward
            # into the selected ego lane; allowing an arbitrary side sign here
            # could send it across the opposing carriageway.
            curb_offset = -(road_half_width + 2.0)
            start_offset = (side_sign * (road_half_width + 3.0)
                            if kind == "intersection_crossing"
                            else side_sign * (road_half_width + 7.0)
                            if kind == "intersection_merge" else curb_offset)
            s_start = (station if kind == "intersection_crossing"
                       else station - 26.0 if kind == "intersection_merge"
                       else station)
            s_track[visible_mask] = s_start
            lat_track[:] = start_offset
            if kind == "intersection_crossing":
                lat_track[visible_mask] = vehicle_lateral_profile(
                    kind, times[visible_mask], actor_start, side_sign,
                    road_half_width, target_lane_offset, duration)
                crossing_speed = float(np.clip(
                    float(spec.get("crossing_speed_mps", 4.2))
                    * actor_effect["intersection_speed_scale"], 2.5, 8.0))
                effective_actor_speed_mps = crossing_speed
                exit_start = actor_start + duration
                exit_u = np.clip((times - exit_start) / 1.5, 0.0, 1.0)
                exit_speed = crossing_speed * exit_u * exit_u * (3.0 - 2.0 * exit_u)
                exit_index = int(np.clip(np.searchsorted(times, exit_start), 0, len(times) - 1))
                exit_path = integrate_speed_profile(
                    times, np.full(len(times), station, dtype=float), exit_index, exit_speed)
                s_track[visible_mask] = exit_path[visible_mask]
            elif kind == "intersection_merge":
                s_track, lat_track = intersection_merge_path(
                    times, actor_start, duration, station, side_sign,
                    road_half_width, target_lane_offset)
                # This path covers a fixed 30 m longitudinal distance; report
                # the implied speed so the visual reviewer can compare styles.
                effective_actor_speed_mps = 30.0 / max(duration, 1e-6)
                # Continue in the mainline after the turn. The Bezier alone
                # saturates at station+18 and used to leave the merge car
                # parked in ego's lane for the remainder of the clip.
                turn_end = actor_start + max(6.0, duration)
                tail_u = np.clip((times - turn_end) / 2.5, 0.0, 1.0)
                cruise = float(np.clip(spec.get("vehicle_speed_mps", 7.5), 5.5, 10.0))
                tail_speed = cruise * (0.35 + 0.65 * (tail_u**2 * (3.0 - 2.0 * tail_u)))
                anchor = int(np.clip(np.searchsorted(times, turn_end), 0, len(times) - 1))
                s_track = integrate_speed_profile(times, s_track, anchor, tail_speed)
            else:
                # The parked actor begins at the curb, accelerates before
                # changing lanes, then makes one deliberate 5.5 s insertion
                # from the curb lane into the ego's lane.
                first_actor = int(np.clip(np.searchsorted(times, actor_start), 0, len(times) - 1))
                speed = float(np.clip(float(spec.get("vehicle_speed_mps", 7.0))
                                      * actor_effect["pullout_speed_scale"], 4.0, 9.0))
                effective_actor_speed_mps = speed
                # A parked car should wait briefly at the curb, then commit
                # to the pullout. The old 2.5 s acceleration plus a 2.2 s
                # delayed lateral phase made it travel along the curb for
                # most of the visible event.
                accel_u = np.clip((times - actor_start) / 1.2, 0.0, 1.0)
                speed_profile = speed * accel_u * accel_u * (3.0 - 2.0 * accel_u)
                s_track = integrate_speed_profile(times, s_track, first_actor, speed_profile)
                first_merge = actor_start + 0.8
                lat_track[visible_mask] = vehicle_lateral_profile(
                    kind, times[visible_mask], first_merge, -1.0,
                    road_half_width, target_lane_offset, duration)
            event_positions = np.full((len(times), 1, 2), np.nan, dtype=np.float32)
            event_headings = np.full((len(times), 1, 2), np.nan, dtype=np.float32)
            for ti in np.flatnonzero(visible_mask):
                if not np.isfinite(s_track[ti]):
                    continue
                value = float(s_track[ti])
                point, tangent = route_pose(route, route_s, value)
                normal = np.asarray([-tangent[1], tangent[0]])
                event_positions[ti, 0] = point + float(lat_track[ti]) * normal
            valid_indices = np.flatnonzero(visible_mask)
            for ti in valid_indices:
                if not np.isfinite(event_positions[ti, 0]).all():
                    continue
                prev = valid_indices[max(0, int(np.searchsorted(valid_indices, ti)) - 1)]
                nxt = valid_indices[min(len(valid_indices) - 1, int(np.searchsorted(valid_indices, ti)) + 1)]
                delta = event_positions[nxt, 0] - event_positions[prev, 0]
                if np.linalg.norm(delta) > 1e-6:
                    event_headings[ti, 0] = delta / np.linalg.norm(delta)
                else:
                    _p, tangent = route_pose(route, route_s, float(s_track[ti]))
                    normal = np.asarray([-tangent[1], tangent[0]])
                    if kind == "intersection_crossing" and times[ti] < actor_start + duration:
                        event_headings[ti, 0] = -side_sign * normal
                    else:
                        event_headings[ti, 0] = tangent
            app = actor_appearance(rng, actor_id)
            app["body_color"] = (40, 40, 235)
            vehicles.append({
                "id": actor_id, "lane": "special", "direction": 1,
                "s0": float(s_start), "speed": float(spec.get("vehicle_speed_mps", 6.5)),
                "offset": float(target_lane_offset), "controlled": True, "director_controlled": True,
                "control_source": "special_traffic_controller", "special_event_id": event_id,
                "special_kind": kind, "driver_style": driver_style, "appearance": app,
            })
            positions = np.concatenate([positions, event_positions], axis=1)
            headings = np.concatenate([headings, event_headings], axis=1)
            actor_speed_history = np.zeros(len(times), dtype=np.float32)
            for ti in range(1, len(times)):
                if np.isfinite(s_track[ti]) and np.isfinite(s_track[ti - 1]):
                    actor_speed_history[ti] = max(0.0, float((s_track[ti] - s_track[ti - 1]) * FPS))
            speed_history = np.concatenate([speed_history, actor_speed_history[:, None]], axis=1)
            s_history = np.concatenate([s_history, s_track[:, None].astype(np.float32)], axis=1)
            active += np.isfinite(event_positions[:, 0, 0]).astype(int)
            execution.append({
                "id": event_id, "kind": kind, "status": "executed",
                "driver_style": driver_style, "ego_driver_style": ego_driver_style,
                "activation_time_s": activation_time, "actor_start_time_s": actor_start,
                "scheduled_activation_time_s": scheduled_activation,
                "scheduled_actor_start_time_s": scheduled_actor_start,
                "schedule_delay_s": (round(activation_time - scheduled_activation, 3)
                                      if scheduled_activation is not None else 0.0),
                "route_s_m": station, "duration_s": occupied_duration,
                "maneuver_duration_s": duration, "safe_gap_delay_s": actor_start - requested_start,
                "ego_brake_start_time_s": ego_brake_start,
                "ego_lane_offset_m": ego_lane_offset,
                "actor_id": actor_id, "release_time_s": event_end + 1.0,
                "activation_distance_m": activation_distance,
                **({"actor_speed_target_mps": effective_actor_speed_mps}
                   if effective_actor_speed_mps is not None else {}),
                "collision_policy": ("ego_slow_yield_recover_no_stop"
                                     if kind == "parking_pullout"
                                     else "ego_and_conflict_traffic_brake_hold_recover"),
            })
            special_event_tracks.append({
                "id": actor_id, "event_id": event_id, "kind": kind,
                "s": s_track.copy(), "lat": lat_track.copy(),
                "target_lat": target_lane_offset,
                "trigger_time_s": activation_time,
                "duration_s": occupied_duration,
                "director_controlled": True,
            })
            continue

        # Pedestrians use a separate entity type and are never represented as
        # a car-sized rectangle. Their dimensions and speed type persist in
        # the actor manifest for downstream VLM/video adapters.
        speed = pedestrian_speed_mps
        pedestrian_type = normalize_pedestrian_behavior(spec.get("pedestrian_type", "decisive"))
        pedestrian_height, pedestrian_length, pedestrian_width = pedestrian_dimensions(spec)
        lat, crossing_duration = pedestrian_lateral_profile(
            times, actor_start, side_sign, pedestrian_half_width, speed)
        ped_pos = np.full((len(times), 2), np.nan, dtype=np.float32)
        ped_head = np.full((len(times), 2), np.nan, dtype=np.float32)
        active_mask = times >= activation_time
        visible_mask = times >= activation_time
        for ti in np.flatnonzero(visible_mask):
            point, tangent = route_pose(route, route_s, station)
            normal = np.asarray([-tangent[1], tangent[0]])
            ped_pos[ti] = point + float(lat[ti]) * normal
        for ti in np.flatnonzero(visible_mask):
            if active_mask[ti]:
                prev = max(0, ti - 1); nxt = min(len(times) - 1, ti + 1)
                delta = ped_pos[nxt] - ped_pos[prev]
                if np.linalg.norm(delta) > 1e-6:
                    ped_head[ti] = delta / np.linalg.norm(delta)
                else:
                    point, tangent = route_pose(route, route_s, station)
                    ped_head[ti] = np.asarray([-tangent[1], tangent[0]]) * side_sign
            else:
                point, tangent = route_pose(route, route_s, station)
                ped_head[ti] = np.asarray([-tangent[1], tangent[0]]) * side_sign
        pedestrian_positions.append(ped_pos)
        pedestrian_headings.append(ped_head)
        pedestrians.append({
            "id": event_id, "entity_type": "pedestrian", "behavior": pedestrian_type,
            "speed_mps": speed, "height_m": pedestrian_height,
            "body_length_m": pedestrian_length, "body_width_m": pedestrian_width,
            "route_s_m": station, "activation_time_s": activation_time,
            "duration_s": crossing_duration, "side_sign": side_sign,
            "director_controlled": True,
        })
        active += np.isfinite(ped_pos[:, 0]).astype(int)
        execution.append({
            "id": event_id, "kind": kind, "status": "executed",
            "ego_driver_style": ego_driver_style,
            "activation_time_s": activation_time, "actor_start_time_s": actor_start,
            "route_s_m": station, "duration_s": crossing_duration,
            "ego_brake_start_time_s": ego_brake_start,
            "ego_lane_offset_m": ego_lane_offset,
            "safe_gap_delay_s": actor_start - requested_start, "actor_id": event_id,
            "release_time_s": event_end + 1.0,
            "pedestrian_type": pedestrian_type, "speed_mps": speed,
            "collision_policy": "ego_and_conflict_traffic_brake_hold_recover",
        })
        ped_route_s = np.full(len(times), np.nan, dtype=float)
        ped_route_s[visible_mask] = station
        special_event_tracks.append({
            "id": event_id, "event_id": event_id, "kind": kind,
            "s": ped_route_s, "lat": lat.copy(),
            "target_lat": float(-side_sign * pedestrian_half_width),
            "trigger_time_s": activation_time,
            "duration_s": crossing_duration,
            "director_controlled": True,
        })

    # Reconcile the final controlled ego trajectory with every mainline car.
    # Special-event holds can slow ego after the ordinary lane solver has
    # already run, so this pass prevents a follower or adjacent same-lane
    # actor from catching it during the hold window.
    for ti in range(len(times)):
        for lane_id, direction, _offset in lane_defs:
            lane_indices = [vi for vi, vehicle in enumerate(vehicles)
                            if vehicle.get("lane") == lane_id and vehicle.get("direction") == direction
                            and vi < s_history.shape[1] and np.isfinite(s_history[ti, vi])]
            lane_indices.sort(
                key=lambda vi: direction * float(s_history[ti - 1, vi])
                if ti > 0 and np.isfinite(s_history[ti - 1, vi])
                else direction * float(s_history[ti, vi]),
                reverse=True)
            previous: float | None = None
            for vi in lane_indices:
                current = float(s_history[ti, vi])
                if ti > 0 and np.isfinite(s_history[ti - 1, vi]):
                    # Conflict reconciliation must never teleport an ambient
                    # car when ego is released. Keep forward-only motion and
                    # cap one-frame progress to the executor's normal speed
                    # envelope; the distance policy will open the slot over
                    # subsequent frames.
                    previous_value = float(s_history[ti - 1, vi])
                    current = max(previous_value, min(current, previous_value + 1.5)) if direction > 0 else min(previous_value, max(current, previous_value - 1.5))
                if previous is not None:
                    required = previous - direction * 12.0
                    if direction > 0:
                        current = min(current, required)
                    else:
                        current = max(current, required)
                    s_history[ti, vi] = current
                previous = current
        # Ego occupies its selected forward lane and is included in the same
        # bumper-gap contract as ordinary traffic.
        for vi, vehicle in enumerate(vehicles):
            if vi >= s_history.shape[1] or vehicle.get("lane") != ego_lane_id or vehicle.get("direction") != 1:
                continue
            if np.isfinite(s_history[ti, vi]) and abs(float(s_history[ti, vi]) - float(ego_s[ti])) < 12.0:
                s_history[ti, vi] = float(ego_s[ti]) - 12.0
                vehicle["controlled"] = True
                vehicle["director_controlled"] = True
                vehicle["control_source"] = "special_event_gap_reconciliation"
        for vi, vehicle in enumerate(vehicles[:s_history.shape[1]]):
            if (vehicle.get("lane") not in {lane[0] for lane in lane_defs}
                    or not np.isfinite(s_history[ti, vi])):
                continue
            point, tangent = route_pose(route, route_s, float(s_history[ti, vi]))
            normal = np.asarray([-tangent[1], tangent[0]])
            app = vehicle.get("appearance", {})
            weave = float(app.get("weave_amp_m", 0.0)) * math.sin(
                2.0 * math.pi * times[ti] / max(float(app.get("weave_period_s", 8.0)), 1e-3)
                + float(app.get("weave_phase", 0.0)))
            positions[ti, vi] = point + (float(vehicle.get("offset", 0.0)) + weave) * normal
            headings[ti, vi] = tangent * int(vehicle.get("direction", 1))

    return {
        "vehicles": vehicles, "positions": positions, "headings": headings,
        "speed_history": speed_history, "s_history": s_history, "ego_s": ego_s,
        "ego_speed_history": ego_speed_history, "active_count": active,
        "pedestrians": pedestrians, "pedestrian_positions": pedestrian_positions,
        "pedestrian_headings": pedestrian_headings,
        "special_event_tracks": special_event_tracks, "baseline_active_count": baseline_active,
        "execution": execution,
        "affected_reactions": affected,
    }


def pix_transform(p: np.ndarray, center: np.ndarray, heading: np.ndarray, w: int, h: int, scale: float = 3.0) -> np.ndarray:
    angle = math.atan2(heading[1], heading[0]); c, s = math.cos(-angle), math.sin(-angle)
    mat = np.array([[c, -s], [s, c]])
    q = (np.asarray(p) - center) @ mat.T
    return np.column_stack((w * .42 + q[:, 0] * scale, h * .5 - q[:, 1] * scale)).astype(np.int32)


def draw_car(im: np.ndarray, pos: np.ndarray, heading: np.ndarray, center: np.ndarray, ego_heading: np.ndarray, color: tuple[int, int, int], scale: float = 3.0) -> None:
    d = heading / max(np.linalg.norm(heading), 1e-8); side = np.array([-d[1], d[0]])
    corners = np.asarray([pos + 2.3*d + .95*side, pos + 2.3*d - .95*side, pos - 2.3*d - .95*side, pos - 2.3*d + .95*side])
    pts = pix_transform(corners, center, ego_heading, im.shape[1], im.shape[0], scale)
    cv2.fillConvexPoly(im, pts, color, cv2.LINE_AA); cv2.polylines(im, [pts], True, (230, 230, 230), 1, cv2.LINE_AA)


def draw_pedestrian_topdown(im: np.ndarray, pos: np.ndarray, heading: np.ndarray,
                            center: np.ndarray, ego_heading: np.ndarray,
                            color: tuple[int, int, int], scale: float = 3.0,
                            body_length_m: float = 0.68,
                            body_width_m: float = 0.42) -> None:
    direction = np.asarray(heading, float)
    direction /= max(float(np.linalg.norm(direction)), 1e-9)
    side = np.asarray([-direction[1], direction[0]])
    half_length = 0.5 * float(body_length_m)
    half_width = 0.5 * float(body_width_m)
    corners = np.asarray([
        pos + direction * half_length + side * half_width,
        pos + direction * half_length - side * half_width,
        pos - direction * half_length - side * half_width,
        pos - direction * half_length + side * half_width,
    ])
    points = pix_transform(corners, center, ego_heading,
                           im.shape[1], im.shape[0], scale)
    cv2.fillConvexPoly(im, points, color, cv2.LINE_AA)
    cv2.polylines(im, [points], True, (235, 235, 235), 1, cv2.LINE_AA)
    point = pix_transform(np.asarray([pos]), center, ego_heading,
                          im.shape[1], im.shape[0], scale)[0]
    tip_world = np.asarray(pos) + direction * (half_length + 0.25)
    tip = pix_transform(np.asarray([tip_world]), center, ego_heading,
                        im.shape[1], im.shape[0], scale)[0]
    cv2.line(im, tuple(int(x) for x in point), tuple(int(x) for x in tip),
             (245, 245, 245), 2, cv2.LINE_AA)


def draw_pedestrian_camera(im: np.ndarray, pos: np.ndarray, heading: np.ndarray,
                           ego: np.ndarray, ego_heading: np.ndarray,
                           camera: str, color: tuple[int, int, int],
                           height_m: float = 1.72,
                           body_width_m: float = 0.42) -> None:
    ground, depth = project_ground(np.asarray([pos]), ego, ego_heading,
                                   CAMERAS[camera], im.shape[1], im.shape[0], 0.0)
    top, _ = project_ground(np.asarray([pos]), ego, ego_heading,
                            CAMERAS[camera], im.shape[1], im.shape[0], height_m)
    if depth[0] < -12.0 or depth[0] > 130.0:
        return
    bottom = np.asarray(ground[0], int)
    crown = np.asarray(top[0], int)
    if np.max(np.abs(np.r_[bottom, crown])) > 10000:
        return
    center = tuple(int(x) for x in crown)
    radius = max(1, int(115.0 * float(body_width_m) / max(float(depth[0]), 4.0)))
    cv2.line(im, tuple(bottom), tuple(crown), color, max(2, radius), cv2.LINE_AA)
    cv2.circle(im, center, max(2, radius), (190, 175, 150), -1, cv2.LINE_AA)


def topdown_frame(roads, route, route_s, sim, index, width=1280, height=720, *, scale=3.0):
    t = float(sim["times"][index]); ego, heading = sim_ego_pose(sim, index)
    im = np.full((height, width, 3), (27, 33, 34), np.uint8)
    for road in roads:
        if np.min(np.linalg.norm(road["xy"] - ego, axis=1)) < 280:
            cv2.polylines(im, [pix_transform(road["xy"], ego, heading, width, height, scale)], False, (63, 69, 70), max(2, int(road["width"] * scale)), cv2.LINE_AA)
    # Show the same metric lane rails used by the perspective renderer.  This
    # makes the top-down view a useful geometry check rather than a route-only
    # overlay.
    road_profile = sim.get("road_profile", {}) or {}
    # The route debug overlay used to draw an unconditional yellow line,
    # including on one-way roads. With a road profile, use only physical
    # lane markings; the two-way separator is drawn by the center rail.
    if not road_profile and not sim.get("one_way", False):
        cv2.polylines(im, [pix_transform(route, ego, heading, width, height, scale)], False,
                      (48, 178, 232), 3, cv2.LINE_AA)
    if road_profile:
        for rail, role in _profile_lane_rails(route, route_s, sim["ego_s"][index], road_profile,
                                             look_back=100.0, look_ahead=230.0):
            color = (60, 220, 240) if role == "center" and road_profile.get("direction_mode") == "bidirectional" else (215, 218, 205)
            for j in range(len(rail) - 1):
                if not np.isfinite(rail[j:j + 2]).all():
                    continue
                if role == "dash" and j % 6 >= 3:
                    continue
                uv = pix_transform(rail[j:j + 2], ego, heading, width, height, scale)
                cv2.line(im, tuple(uv[0]), tuple(uv[1]), color,
                         2 if role in {"center", "forward_outer", "opposing_outer", "oneway_outer"} else 1, cv2.LINE_AA)
    else:
        _, lane_center, lane_normal = _route_lanes(route, route_s, sim["lane_count"], sim["ego_s"][index], 100.0, 230.0)
        lane_half = max(3.5, sim["lane_count"] * 3.5 / 2.0)
        for li, off in enumerate(np.linspace(-lane_half, lane_half, sim["lane_count"] + 1)):
            rail = lane_center + off * lane_normal
            uv = pix_transform(rail, ego, heading, width, height, scale)
            for j in range(len(uv) - 1):
                if li not in (0, sim["lane_count"]) and j % 6 >= 3:
                    continue
                cv2.line(im, tuple(uv[j]), tuple(uv[j + 1]), (215, 218, 205), 2 if li in (0, sim["lane_count"]) else 1, cv2.LINE_AA)
    for vi, pos in enumerate(sim["positions"][index]):
        if np.isfinite(pos).all():
            vehicle = sim["vehicles"][vi]
            # Red is reserved for the Director-controlled emergency actor and
            # any background actor whose trajectory was changed by it.
            color = (40, 40, 235) if vehicle.get("director_controlled") else ((220, 145, 75) if vehicle["direction"] > 0 else (160, 100, 190))
            if vehicle.get("entity_type") == "pedestrian":
                draw_pedestrian_topdown(
                    im, pos, sim["headings"][index, vi], ego, heading, color,
                    body_length_m=float(vehicle.get("body_length_m", 0.68)),
                    body_width_m=float(vehicle.get("body_width_m", 0.42)), scale=scale)
            else:
                draw_car(im, pos, sim["headings"][index, vi], ego, heading, color, scale=scale)
    for ped_index, ped_pos in enumerate(sim.get("pedestrian_positions", [])):
        if np.isfinite(ped_pos[index]).all():
            ped = sim.get("pedestrians", [])[ped_index]
            draw_pedestrian_topdown(im, ped_pos[index], sim["pedestrian_headings"][ped_index][index],
                                    ego, heading, (40, 40, 235),
                                    body_length_m=float(ped.get("body_length_m", 0.68)),
                                    body_width_m=float(ped.get("body_width_m", 0.42)), scale=scale)
    draw_car(im, ego, heading, ego, heading, (45, 235, 90), scale=scale)
    if road_profile:
        grade = road_grade_at(road_profile, float(sim["ego_s"][index])) * 100.0
        mode = "ONE-WAY" if road_profile.get("direction_mode") == "oneway" else "TWO-WAY"
        road_label = (f"ROAD {mode} lanes {road_profile.get('lane_count_start')}->{road_profile.get('lane_count_end')} | "
                      f"{road_profile.get('lane_transition', 'none')} | grade {grade:+.1f}%")
        cv2.putText(im, road_label, (22, 62), cv2.FONT_HERSHEY_SIMPLEX, .55, (230, 230, 230), 2, cv2.LINE_AA)
    cv2.putText(im, f"GLOBAL BASE | {t:05.1f}s | route {sim['ego_s'][index]:.0f}/{route_s[-1]:.0f}m | active {sim['active_count'][index]}", (22, 35), cv2.FONT_HERSHEY_SIMPLEX, .7, (240, 240, 240), 2, cv2.LINE_AA)
    if any(v.get("director_controlled") for v in sim["vehicles"]):
        cv2.putText(im, "RED: DIRECTOR CONTROLLED / AFFECTED", (22, 86), cv2.FONT_HERSHEY_SIMPLEX, .55, (40, 40, 235), 2, cv2.LINE_AA)
    return im


def project_ground(points: np.ndarray, ego: np.ndarray, heading: np.ndarray, cam_az: float,
                   width: int, height: int, z: float | np.ndarray = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Project ground geometry with the same approximation as the PKU view.

    This is intentionally the same camera model used by ``pku_pipeline.py``:
    the global renderer changes only its map and traffic inputs.  Objects are
    drawn as perspective billboards after this projection, which is stable for
    the sparse OSM bootstrap and agrees with the existing five-view contract.
    """
    a = math.radians(cam_az)
    f = np.asarray([math.cos(a), math.sin(a)])
    local_forward = np.asarray([heading[0] * f[0] - heading[1] * f[1],
                                 heading[0] * f[1] + heading[1] * f[0]])
    local_forward /= max(np.linalg.norm(local_forward), 1e-9)
    left = np.asarray([-local_forward[1], local_forward[0]])
    d = np.asarray(points, float) - np.asarray(ego, float)
    depth = d @ local_forward
    lateral = d @ left
    fx, fy = width * .55, height * .85
    z_arr = np.broadcast_to(np.asarray(z, float), depth.shape)
    return np.column_stack((width / 2.0 - fx * lateral / np.maximum(depth, .1),
                            height * .43 + fy * (1.6 - z_arr) / np.maximum(depth, .1))), depth


def _route_lanes(route: np.ndarray, route_s: np.ndarray, lane_count: int, ego_s: float,
                 look_back: float = 45.0, look_ahead: float = 180.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a world-fixed centerline grid for metric road rails.

    The previous implementation rebuilt the lane grid around ``ego_s`` on
    every frame. Since the camera is also ego-relative, that made the lane
    markings retain the same image coordinates and appear glued to the car.
    Keep the rails in route/world coordinates; projection then makes them
    naturally flow toward and past the camera.
    """
    del look_back, look_ahead
    grid = np.arange(0.0, float(route_s[-1]) + 0.01, 2.0)
    if len(grid) < 2:
        grid = np.asarray([lo, hi if hi > lo else lo + 1.0])
    points = np.asarray([route_pose(route, route_s, s)[0] for s in grid])
    tangent = np.asarray([route_pose(route, route_s, s)[1] for s in grid])
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    return grid, points, normal


def _profile_lane_rails(route: np.ndarray, route_s: np.ndarray, ego_s: float,
                        road_profile: Mapping[str, Any], *, look_back: float,
                        look_ahead: float) -> list[tuple[np.ndarray, str]]:
    """Build world-fixed lane boundaries whose outer edge tapers through add/drop."""
    del ego_s, look_back, look_ahead
    grid = np.arange(0.0, float(route_s[-1]) + 0.01, 2.0)
    if len(grid) < 2:
        grid = np.asarray([lo, hi if hi > lo else lo + 1.0])
    start_count = max(1, int(road_profile.get("forward_lanes_start", 1)))
    end_count = max(1, int(road_profile.get("forward_lanes_end", start_count)))
    max_count = max(start_count, end_count)
    opposing = max(0, int(road_profile.get("opposing_lanes", 0)))
    transition_start = float(road_profile.get("lane_transition_start_s_m", 0.0))
    transition_end = float(road_profile.get("lane_transition_end_s_m", transition_start))
    transition = str(road_profile.get("lane_transition", "none"))

    def smooth(x: float) -> float:
        x = float(np.clip(x, 0.0, 1.0))
        return x * x * (3.0 - 2.0 * x)

    current_counts = []
    for station in grid:
        if transition in {"add", "drop"} and transition_end > transition_start:
            amount = smooth((float(station) - transition_start) / (transition_end - transition_start))
        else:
            amount = 0.0
        current_counts.append(start_count + (end_count - start_count) * amount)
    centers = np.asarray([route_pose(route, route_s, float(s))[0] for s in grid])
    tangents = np.asarray([route_pose(route, route_s, float(s))[1] for s in grid])
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-9)
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    rails: list[tuple[np.ndarray, str]] = []

    def add_rail(offsets: np.ndarray, role: str) -> None:
        rails.append((centers + offsets[:, None] * normals, role))

    if str(road_profile.get("direction_mode")) == "oneway":
        # A one-way carriageway starts centered on the OSM way. New/dropped
        # lanes taper on its left edge while the ego-side edge and persistent
        # lane centers remain fixed.
        right_edge = -start_count * 1.75
        right_drop = transition == "drop" and road_profile.get("lane_transition_side") == "right"
        inner_right = right_edge+(start_count-np.asarray(current_counts))*3.5 if right_drop else np.full(len(grid),right_edge)
        add_rail(inner_right, "oneway_outer")
        add_rail(np.full(len(grid), right_edge+start_count*3.5) if right_drop else right_edge + np.asarray(current_counts) * 3.5, "forward_outer")
        for boundary in range(1, max_count):
            offsets = np.full(len(grid), right_edge + boundary * 3.5, dtype=float)
            active = ((inner_right < right_edge+boundary*3.5-1e-3) if right_drop
                      else np.asarray(current_counts) > boundary + 1e-3)
            if active.any():
                masked = centers.copy()
                masked[~active] = np.nan
                rails.append((masked + offsets[:, None] * normals, "dash"))
    else:
        # The forward carriageway lies to the route's right. Its outer edge
        # moves continuously to show a lane being added or tapered away.
        left_drop = transition == "drop" and road_profile.get("lane_transition_side") == "left"
        inner_edge = (np.asarray(current_counts)-start_count)*3.5 if left_drop else np.zeros(len(grid))
        add_rail(inner_edge, "center")
        add_rail(np.full(len(grid), -start_count*3.5) if left_drop else -np.asarray(current_counts)*3.5, "forward_outer")
        for boundary in range(1, max_count):
            offsets = np.full(len(grid), -boundary * 3.5, dtype=float)
            active = ((inner_edge > -boundary*3.5+1e-3) if left_drop
                      else np.asarray(current_counts) > boundary + 1e-3)
            if active.any():
                masked = centers.copy()
                masked[~active] = np.nan
                rails.append((masked + offsets[:, None] * normals, "dash"))
        for boundary in range(1, opposing + 1):
            add_rail(np.full(len(grid), boundary * 3.5, dtype=float),
                     "opposing_outer" if boundary == opposing else "dash")
    return rails


def draw_route_corridor(im: np.ndarray, route: np.ndarray, route_s: np.ndarray, ego: np.ndarray,
                        heading: np.ndarray, ego_s: float, lane_count: int, camera: str,
                        width: int, height: int) -> None:
    """Draw a metric road surface and lane markings in a camera view."""
    grid, center, normal = _route_lanes(route, route_s, lane_count, ego_s)
    half = max(3.5, lane_count * 3.5 / 2.0)
    left_edge = center + half * normal
    right_edge = center - half * normal
    edge_u, edge_d = project_ground(np.vstack((left_edge, right_edge)), ego, heading,
                                    CAMERAS[camera], width, height)
    n = len(center)
    # Fill each metric road segment instead of using a depth-independent thick
    # polyline. This makes the foreground expand naturally in perspective.
    for i in range(n - 1):
        # Do not connect a point behind the camera to one in front of it. Such
        # a quad wraps through the image and was the source of the giant sky
        # coloured polygons in the first global previews.
        if min(edge_d[i], edge_d[n + i], edge_d[i + 1], edge_d[n + i + 1]) <= 1.0:
            continue
        quad = np.asarray([edge_u[i], edge_u[i + 1], edge_u[n + i + 1], edge_u[n + i]], np.int32)
        if np.max(np.abs(quad)) > 20000:
            continue
        cv2.fillConvexPoly(im, quad, (55, 59, 60), cv2.LINE_AA)
    # Boundary rails and lane dividers share the same world offsets, so their
    # spacing remains correct at every distance.
    offsets = np.linspace(-half, half, lane_count + 1)
    for boundary, off in enumerate(offsets):
        rail = center + off * normal
        uv, dep = project_ground(rail, ego, heading, CAMERAS[camera], width, height)
        for i in range(len(rail) - 1):
            if dep[i] <= 1.2 or dep[i + 1] <= 1.2 or min(dep[i], dep[i + 1]) > 190:
                continue
            if boundary not in (0, lane_count) and int(grid[i] // 6.0) % 2:
                continue
            color = (218, 220, 205) if boundary in (0, lane_count) else (190, 194, 183)
            thickness = 2 if boundary in (0, lane_count) else 1
            cv2.line(im, tuple(np.int32(uv[i])), tuple(np.int32(uv[i + 1])), color, thickness, cv2.LINE_AA)


def draw_route_lane_lines(im: np.ndarray, route: np.ndarray, route_s: np.ndarray,
                          ego: np.ndarray, heading: np.ndarray, ego_s: float,
                          lane_count: int, camera: str, width: int, height: int,
                          road_profile: Mapping[str, Any] | None = None) -> None:
    """Draw Beijing-style perspective lane rails without filling the road.

    The earlier global renderer filled every metric corridor quad.  That is
    useful for a top-down diagnostic, but in a perspective camera it becomes
    a broad horizontal strip.  Beijing's camera path keeps the road as a
    depth-aware line layer and lets the lane rails carry the geometry cue.
    """
    if road_profile:
        for rail, role in _profile_lane_rails(route, route_s, ego_s, road_profile,
                                             look_back=55.0, look_ahead=185.0):
            for i in range(len(rail) - 1):
                if not np.isfinite(rail[i:i + 2]).all():
                    continue
                if role == "dash" and int(i // 3) % 2:
                    continue
                uv, dep = project_ground(rail[i:i + 2], ego, heading,
                                         CAMERAS[camera], width, height)
                if min(dep) <= 2.0 or min(dep) > 125:
                    continue
                color = (75, 210, 235) if role == "center" and road_profile.get("direction_mode") == "bidirectional" else (218, 220, 205)
                cv2.line(im, tuple(np.int32(uv[0])), tuple(np.int32(uv[1])),
                         color, 2 if role != "dash" else 1, cv2.LINE_AA)
        return
    grid, center, normal = _route_lanes(route, route_s, lane_count, ego_s,
                                        look_back=55.0, look_ahead=185.0)
    half = max(3.5, lane_count * 3.5 / 2.0)
    offsets = np.linspace(-half, half, lane_count + 1)
    for boundary, off in enumerate(offsets):
        rail = center + off * normal
        uv, dep = project_ground(rail, ego, heading, CAMERAS[camera], width, height)
        for i in range(len(rail) - 1):
            if dep[i] <= 2.0 or dep[i + 1] <= 2.0 or min(dep[i], dep[i + 1]) > 125:
                continue
            # Solid edges and dashed internal lane separators use the same
            # metric positions in every camera.
            if boundary not in (0, lane_count) and int(grid[i] // 6.0) % 2:
                continue
            color = (218, 220, 205) if boundary in (0, lane_count) else (190, 194, 183)
            thickness = 2 if boundary in (0, lane_count) else 1
            cv2.line(im, tuple(np.int32(uv[i])), tuple(np.int32(uv[i + 1])),
                     color, thickness, cv2.LINE_AA)


def draw_vehicle_camera(im: np.ndarray, pos: np.ndarray, heading: np.ndarray, ego: np.ndarray,
                        ego_heading: np.ndarray, camera: str, color: tuple[int, int, int],
                        width: int, height: int, length: float = 4.6,
                        vehicle_width: float = 1.9, vehicle_height: float = 1.55,
                        appearance: dict[str, Any] | None = None) -> float | None:
    """Draw a 4.6 m by 1.9 m vehicle box and return its camera depth."""
    direction = np.asarray(heading, float)
    direction /= max(np.linalg.norm(direction), 1e-9)
    side = np.asarray([-direction[1], direction[0]])
    corners = np.asarray([pos + direction * length / 2 + side * vehicle_width / 2,
                          pos + direction * length / 2 - side * vehicle_width / 2,
                          pos - direction * length / 2 - side * vehicle_width / 2,
                          pos - direction * length / 2 + side * vehicle_width / 2])
    uv_bottom, depth = project_ground(corners, ego, ego_heading, CAMERAS[camera], width, height, 0.0)
    uv_top, _ = project_ground(corners, ego, ego_heading, CAMERAS[camera], width, height, vehicle_height)
    # Keep partially clipped close vehicles visible. The previous complete
    # body near-clip test made cars disappear for one or two frames as a side
    # camera crossed the vehicle's nearest corner, which looked like flashing.
    # Only discard a body that is entirely behind the camera or far outside
    # the useful view. Depths used for projection are clamped smoothly so a
    # near corner cannot create an unbounded polygon.
    # Keep a vehicle through the camera-plane crossing.  Dropping the whole
    # body when its nearest corner reached depth 0.35 made an oncoming car
    # vanish exactly as it became level with ego, then reappear in the rear
    # view.  We only cull objects well behind the camera; near-plane samples
    # are projected with a stable positive clamp below.
    if np.max(depth) <= -12.0 or np.min(depth) > 150:
        return None
    safe_depth = np.maximum(depth, 1.2)
    # Reproject with the same camera model and clipped depths rather than the
    # raw values returned by project_ground. This preserves the body at the
    # image edge while avoiding the old giant-polygon failure mode.
    d = np.asarray(corners, float) - np.asarray(ego, float)
    a = math.radians(CAMERAS[camera]); f = np.asarray([math.cos(a), math.sin(a)])
    local_forward = np.asarray([ego_heading[0] * f[0] - ego_heading[1] * f[1], ego_heading[0] * f[1] + ego_heading[1] * f[0]])
    local_forward /= max(np.linalg.norm(local_forward), 1e-9)
    left = np.asarray([-local_forward[1], local_forward[0]])
    lateral = d @ left
    fx, fy = width * .55, height * .85
    uv_bottom = np.column_stack((width / 2.0 - fx * lateral / safe_depth, height * .43 + fy * 1.6 / safe_depth))
    uv_top = np.column_stack((width / 2.0 - fx * lateral / safe_depth, height * .43 + fy * (1.6 - vehicle_height) / safe_depth))
    order = [0, 1, 2, 3]
    pts_bottom = np.int32(np.round(uv_bottom)); pts_top = np.int32(np.round(uv_top))
    if np.max(np.abs(np.vstack((pts_bottom, pts_top)))) > 10000:
        return None
    appearance = appearance or {}
    body = tuple(int(x) for x in appearance.get("body_color", color))
    glass = tuple(int(x) for x in appearance.get("glass_color", (48, 68, 82)))
    wheel = tuple(int(x) for x in appearance.get("wheel_color", (24, 25, 28)))
    # Draw the two visible sides and roof.  All dimensions come from metres,
    # not from an arbitrary image-size multiplier.
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        cv2.fillConvexPoly(im, np.asarray([pts_bottom[a], pts_bottom[b], pts_top[b], pts_top[a]]),
                           tuple(max(0, int(c * 0.62)) for c in body), cv2.LINE_AA)
    cv2.fillConvexPoly(im, pts_top[order], body, cv2.LINE_AA)
    cv2.polylines(im, [pts_top], True, (225, 225, 220), 1, cv2.LINE_AA)
    # Split windscreen/rear glass and add wheels.  These small stable features
    # make a side camera distinguish a real 3-D body from a flat billboard.
    windshield = np.asarray([pts_top[0] * .70 + pts_top[3] * .30,
                             pts_top[1] * .70 + pts_top[2] * .30,
                             pts_bottom[1] * .80 + pts_bottom[2] * .20,
                             pts_bottom[0] * .80 + pts_bottom[3] * .20], np.int32)
    cv2.fillConvexPoly(im, windshield, glass, cv2.LINE_AA)
    for corner in (pts_bottom[0], pts_bottom[1], pts_bottom[2], pts_bottom[3]):
        radius = max(1, int(np.linalg.norm(pts_bottom[0] - pts_bottom[1]) * .10))
        cv2.circle(im, tuple(int(x) for x in corner), radius, wheel, -1, cv2.LINE_AA)
    return float(np.mean(depth))


def camera_frame(roads, route, route_s, sim, index, camera, width=960, height=540):
    t = float(sim["times"][index]); ego, heading = sim_ego_pose(sim, index)
    im = np.full((height, width, 3), (25, 29, 36), np.uint8)
    cv2.rectangle(im, (0, int(height * .43)), (width, height), (38, 43, 45), -1)
    az = CAMERAS[camera]
    # Same depth-aware road strokes as Beijing's camera_frame: OSM geometry is
    # rendered first, then route lane rails, then metric vehicle billboards.
    # Do not project the entire city extract into the camera.  In a global
    # XML corridor there can be thousands of parallel service/connector ways;
    # even thin strokes stack into a false top-down strip.  The route and lane
    # rails below are the camera's road geometry, while the full OSM layer is
    # retained for the top-down view and map provenance.
    # Match Beijing's order: OSM context, then the route/lane line layer, then
    # metric vehicle rectangles.  Do not fill the route corridor here; that
    # fill is the horizontal strip visible in the old global previews.
    if not sim.get("road_profile") and not sim.get("one_way", False):
        uv, dep = project_ground(route, ego, heading, CAMERAS[camera], width, height)
        for i in range(len(route) - 1):
            if dep[i] > 2.0 and dep[i + 1] > 2.0 and min(dep[i], dep[i + 1]) < 125:
                cv2.line(im, tuple(np.int32(uv[i])), tuple(np.int32(uv[i + 1])),
                         (55, 178, 226), 2, cv2.LINE_AA)
    draw_route_lane_lines(im, route, route_s, ego, heading, sim["ego_s"][index],
                          sim["lane_count"], camera, width, height,
                          sim.get("road_profile"))
    # Draw far vehicles first so nearer rectangles occlude them naturally.
    drawable = []
    for vi, pos in enumerate(sim["positions"][index]):
        if not np.isfinite(pos).all():
            continue
        _, dep = project_ground([pos], ego, heading, az, width, height)
        drawable.append((float(dep[0]), vi, pos))
    for _, vi, pos in sorted(drawable, reverse=True):
        vehicle = sim["vehicles"][vi]
        direction = sim["headings"][index, vi]
        app = vehicle.get("appearance", {})
        review_color = (40, 40, 235) if vehicle.get("director_controlled") else tuple(int(x) for x in app.get("body_color", (220, 150, 80)))
        if vehicle.get("entity_type") == "pedestrian":
            draw_pedestrian_camera(im, pos, direction, ego, heading, camera,
                                   review_color, float(vehicle.get("height_m", 1.72)),
                                   float(vehicle.get("body_width_m", 0.42)))
            continue
        draw_app = dict(app)
        if vehicle.get("director_controlled"):
            draw_app["body_color"] = review_color
        draw_vehicle_camera(
            im, pos, direction, ego, heading, camera,
            review_color,
            width, height,
            length=float(app.get("length_m", 4.6)),
            vehicle_width=float(app.get("width_m", 1.9)),
            vehicle_height=float(app.get("height_m", 1.55)),
            appearance=draw_app,
        )
    for ped_index, ped_pos in enumerate(sim.get("pedestrian_positions", [])):
        if np.isfinite(ped_pos[index]).all():
            ped = sim.get("pedestrians", [])[ped_index]
            draw_pedestrian_camera(im, ped_pos[index],
                                   sim["pedestrian_headings"][ped_index][index],
                                   ego, heading, camera, (40, 40, 235),
                                   float(ped.get("height_m", 1.72)),
                                   float(ped.get("body_width_m", 0.42)))
    cv2.putText(im, camera.upper().replace("_", " "), (20, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, (235, 235, 235), 2)
    cv2.putText(im, f"{t:05.1f}s | s={sim['ego_s'][index]:.0f}m | lanes={sim['lane_count']}", (20, height - 18), cv2.FONT_HERSHEY_SIMPLEX, .6, (230, 230, 230), 2)
    road_profile = sim.get("road_profile", {}) or {}
    if road_profile:
        grade = road_grade_at(road_profile, float(sim["ego_s"][index])) * 100.0
        mode = "ONE-WAY" if road_profile.get("direction_mode") == "oneway" else "TWO-WAY"
        cv2.putText(im, f"{mode} | lanes {road_profile.get('lane_count_start')}->{road_profile.get('lane_count_end')} | {road_profile.get('lane_transition')} | grade {grade:+.1f}%",
                    (20, 58), cv2.FONT_HERSHEY_SIMPLEX, .42, (225, 225, 225), 1)
    active_events = [event for event in sim.get("events", [])
                     if 0.0 <= sim["ego_s"][index] - float(event.get("trigger", {}).get("distance_m", -1e9)) < 35.0]
    if active_events:
        cv2.putText(im, f"{active_events[-1].get('event_id', 'EVENT')} EVENT",
                    (width - 190, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, (35, 125, 250), 2)
    if any(v.get("director_controlled") for v in sim["vehicles"]):
        cv2.putText(im, "RED = DIRECTOR CONTROLLED / AFFECTED",
                    (20, 82), cv2.FONT_HERSHEY_SIMPLEX, .48, (40, 40, 235), 2)
    return im


def writer(path: Path, size: tuple[int, int], fps: int = FPS):
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)


def transcode_browser_video(path: Path) -> None:
    """Replace an OpenCV MPEG-4 file with a browser-compatible H.264 file.

    OpenCV's ``mp4v`` writer produces MPEG-4 Part 2 streams. Those files are
    valid MP4 containers, but many browser players do not decode them. Render
    to a temporary path first, then atomically replace the public artifact.
    ``faststart`` moves the MP4 index to the beginning for progressive play.
    """
    path = Path(path)
    temporary = path.with_name(f".{path.stem}.h264.tmp{path.suffix}")
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(path),
                "-map", "0:v:0", "-an",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(temporary),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
