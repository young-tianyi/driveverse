"""Deterministic road and driver profiles shared by planner and executor."""
from __future__ import annotations

import random
from typing import Any, Mapping


DRIVER_STYLES = ("cautious", "normal", "reckless")


def event_road_requirements(actions: Any) -> dict[str, Any]:
    """Return benchmark topology requirements implied by planned actions.

    The synthetic benchmark deliberately uses a conservative convention for
    lateral insertion modules: both cut-ins and curbside pull-outs are placed
    on a two-way road with at least two lanes in each direction.  This is a
    benchmark design constraint, rather than a claim that the maneuvers are
    impossible on every narrower real road.
    """
    if isinstance(actions, str):
        actions = [actions]
    values = {str(item).strip().lower() for item in (actions or [])}
    lateral = bool(values & {
        "cut_in", "left_cutin", "right_cutin", "lane_change",
        "lane_change_insertion", "parking_pullout", "parking_insertion",
        "parked_vehicle_pullout",
    })
    return {
        "requires_bidirectional": lateral,
        "minimum_total_lanes": 4 if lateral else 2,
        "minimum_forward_lanes": 2 if lateral else 1,
        "reason": "cut_in_or_parking_pullout" if lateral else "no_lateral_insertion_requirement",
    }


def road_profile_meets_event_requirements(profile: Mapping[str, Any], actions: Any) -> bool:
    requirements = event_road_requirements(actions)
    return (
        (not requirements["requires_bidirectional"] or profile.get("direction_mode") == "bidirectional")
        and int(profile.get("lane_count_max", 0) or 0) >= requirements["minimum_total_lanes"]
        and int(profile.get("traffic_forward_lanes", profile.get("forward_lanes_start", 0)) or 0)
        >= requirements["minimum_forward_lanes"]
    )

# Style effects are deliberately bounded. A reckless driver can create a
# sharper threat, but the executor's geometric safety limits still win.
DRIVER_STYLE_EFFECTS: dict[str, dict[str, float]] = {
    "cautious": {
        "speed_scale": 0.90, "accel_scale": 0.78, "following_gap_m": 14.0,
        "lead_gap_delta_m": 3.0, "lead_decel_delta_mps2": 1.1,
        "lead_duration_delta_s": 0.45, "cutin_gap_delta_m": 3.0,
        "cutin_speed_delta_mps": -0.7, "cutin_duration_delta_s": 1.0,
        "pullout_speed_scale": 0.82, "merge_duration_delta_s": 1.2,
        "intersection_speed_scale": 0.88,
        "ego_reaction_delta_s": -0.12, "ego_decel_scale": 0.92,
        "ego_standoff_delta_m": 0.8,
    },
    "normal": {
        "speed_scale": 1.0, "accel_scale": 1.0, "following_gap_m": 12.0,
        "lead_gap_delta_m": 0.0, "lead_decel_delta_mps2": 0.0,
        "lead_duration_delta_s": 0.0, "cutin_gap_delta_m": 0.0,
        "cutin_speed_delta_mps": 0.0, "cutin_duration_delta_s": 0.0,
        "pullout_speed_scale": 1.0, "merge_duration_delta_s": 0.0,
        "intersection_speed_scale": 1.0,
        "ego_reaction_delta_s": 0.0, "ego_decel_scale": 1.0,
        "ego_standoff_delta_m": 0.0,
    },
    "reckless": {
        "speed_scale": 1.08, "accel_scale": 1.30, "following_gap_m": 10.5,
        "lead_gap_delta_m": -3.0, "lead_decel_delta_mps2": -0.8,
        "lead_duration_delta_s": -0.2, "cutin_gap_delta_m": -3.0,
        "cutin_speed_delta_mps": 1.0, "cutin_duration_delta_s": -0.5,
        "pullout_speed_scale": 1.12, "merge_duration_delta_s": -0.8,
        "intersection_speed_scale": 1.10,
        "ego_reaction_delta_s": 0.18, "ego_decel_scale": 1.08,
        "ego_standoff_delta_m": -0.7,
    },
}


def normalize_driver_style(value: Any, fallback: str = "normal") -> str:
    style = str(value or "").strip().lower()
    return style if style in DRIVER_STYLES else fallback


def choose_driver_style(seed: int, requested: str = "auto", *, salt: int = 0) -> str:
    requested = str(requested or "auto").strip().lower()
    if requested in DRIVER_STYLES:
        return requested
    rng = random.Random(int(seed) + int(salt) * 104729 + 773)
    # Normal drivers remain the common case while edge styles are deliberately
    # sampled often enough to exercise their executors.
    return rng.choices(DRIVER_STYLES, weights=(0.28, 0.44, 0.28), k=1)[0]


def make_road_profile(seed: int, *, lane_count: int | None = None,
                      direction: str = "auto", grade: str = "auto",
                      lane_transition: str = "auto") -> dict[str, Any]:
    """Select a reproducible road topology without changing the source map."""
    rng = random.Random(int(seed) + 881726)
    lanes = int(lane_count) if lane_count is not None else rng.choice((2, 3, 4, 5, 6))
    lanes = max(2, min(6, lanes))
    direction = str(direction or "auto").lower()
    if direction == "auto":
        # Keep the benchmark representative of ordinary two-way urban roads;
        # one-way roads remain available through an explicit direction flag.
        direction = rng.choices(("bidirectional", "oneway"), weights=(0.85, 0.15), k=1)[0]
    if direction not in {"bidirectional", "oneway"}:
        direction = "bidirectional"
    grade = str(grade or "auto").lower()
    if grade == "auto":
        grade = rng.choices(("flat", "uphill", "downhill"), weights=(0.36, 0.32, 0.32), k=1)[0]
    if grade not in {"flat", "uphill", "downhill"}:
        grade = "flat"
    transition = str(lane_transition or "auto").lower()
    if transition == "auto":
        # The base benchmark clip should keep a stable cross-section. Lane
        # add/drop remains available for dedicated topology tests via an
        # explicit ``lane_transition`` argument.
        transition = "none"
    if transition not in {"none", "add", "drop"}:
        transition = "none"

    if direction == "oneway":
        forward_start, opposing = lanes, 0
    else:
        forward_start, opposing = (lanes + 1) // 2, lanes // 2
    forward_end = forward_start
    if transition == "add" and forward_start < 6:
        forward_end += 1
    elif transition == "drop" and forward_start > 1:
        forward_end -= 1
    else:
        transition = "none"

    return {
        "schema_version": "road.profile.v1",
        "lane_count_start": int(forward_start + opposing),
        "lane_count_end": int(forward_end + opposing),
        "lane_count_max": int(max(forward_start, forward_end) + opposing),
        "forward_lanes_start": int(forward_start),
        "forward_lanes_end": int(forward_end),
        "opposing_lanes": int(opposing),
        "direction_mode": direction,
        "grade_mode": grade,
        "grade_percent": {"flat": 0.0, "uphill": 4.0, "downhill": -4.0}[grade],
        "lane_transition": transition,
        # Traffic is seeded only into lanes that persist through the taper.
        # The added/dropping lane is represented as a clear merge/ramp lane so
        # the current single-centerline traffic model cannot put actors beyond
        # a lane closure or create overlaps while changing lane count.
        "traffic_forward_lanes": int(min(forward_start, forward_end)),
        "transition_lane_traffic": "empty_taper_lane",
    }


def materialize_road_profile(profile: Mapping[str, Any], *, clip_start_m: float,
                              duration_s: float) -> dict[str, Any]:
    out = dict(profile)
    out["grade_start_s_m"] = round(float(clip_start_m), 2)
    out["grade_end_s_m"] = round(float(clip_start_m) + max(1.0, float(duration_s)) * 7.5, 2)
    transition_start = float(clip_start_m) + max(8.0, float(duration_s) * 7.0 * 0.18)
    transition_length = float(max(12.0, min(120.0, float(duration_s) * 7.0 * 0.42)))
    out["lane_transition_start_s_m"] = round(transition_start, 2)
    out["lane_transition_end_s_m"] = round(transition_start + transition_length, 2)
    out["lane_transition_length_m"] = round(transition_length, 2)
    return out


def prepare_lane_drop_profile(profile: Mapping[str, Any], *, source_side: str,
                             participant_count: int, clip_start_m: float,
                             duration_s: float) -> dict[str, Any]:
    """Seed the disappearing lane before binding actors, keeping ego persistent.

    Generic traffic keeps taper lanes empty. This dedicated module instead
    seeds a bounded roster in its real source lane and delegates their motion
    to Solver. Lane centers stay fixed; the selected edge actually tapers.
    """
    out = dict(profile)
    n = int(out['forward_lanes_start'])
    if n < 2 or source_side not in {'left', 'right'}:
        raise ValueError('lane-drop competition requires an adjacent forward source lane')
    source = n-1 if source_side == 'left' else 0
    target = source-1 if source_side == 'left' else 1
    opposing = int(out.get('opposing_lanes', 0))
    onset = float(clip_start_m) + max(45., float(duration_s)*7.*.75)
    length = max(100., float(duration_s)*7.)
    out.update(lane_transition='drop', lane_transition_side=source_side,
               forward_lanes_end=n-1, lane_count_start=n+opposing,
               lane_count_end=n-1+opposing, lane_count_max=n+opposing,
               traffic_forward_lanes=n, source_lane_id=f'f{source}',
               ego_lane_id=f'f{target}', transition_lane_traffic='solver_managed',
               transition_lane_actor_count=max(1, min(4, int(participant_count))),
               lane_transition_start_s_m=round(onset,2),
               lane_transition_end_s_m=round(onset+length,2),
               lane_transition_length_m=round(length,2))
    return out


def driver_effect(style: Any) -> dict[str, float]:
    return DRIVER_STYLE_EFFECTS[normalize_driver_style(style)]


def road_grade_at(profile: Mapping[str, Any] | None, route_s_m: float) -> float:
    """Return a smooth grade fraction (e.g. 0.04 for a 4% uphill)."""
    if not profile:
        return 0.0
    grade = float(profile.get("grade_percent", 0.0) or 0.0) / 100.0
    start = float(profile.get("grade_start_s_m", 0.0) or 0.0)
    end = float(profile.get("grade_end_s_m", start) or start)
    if grade == 0.0 or end <= start:
        return 0.0
    # Smooth entry/exit over 20 m to avoid a sudden longitudinal acceleration.
    x = float(route_s_m)
    enter = max(0.0, min(1.0, (x - start) / 20.0))
    leave = max(0.0, min(1.0, (end - x) / 20.0))
    smooth = lambda u: u * u * (3.0 - 2.0 * u)
    return grade * smooth(enter) * smooth(leave)
