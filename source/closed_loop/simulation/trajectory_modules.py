"""Independent motion-control modules used by composed scenario phases.

Each module returns a trajectory signal.  The scenario executor composes the
signals on a stable actor track; modules themselves do not mutate actors or
depend on one another's internal state.
"""
from __future__ import annotations

from typing import Any

import numpy as np


PEDESTRIAN_SPEEDS_MPS = {
    "decisive": 2.8,
    "slow": 2.2,
    "hesitant": 1.6,
}


def _smoothstep5(u: np.ndarray | float) -> np.ndarray | float:
    x = np.clip(u, 0.0, 1.0)
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def lane_change_lateral_profile(times: np.ndarray, trigger_time_s: float,
                                duration_s: float, source_offset_m: float,
                                target_offset_m: float) -> np.ndarray:
    """Return a C2-continuous lateral lane-change profile."""
    times = np.asarray(times, dtype=float)
    duration = max(5.0, float(duration_s))
    u = (times - float(trigger_time_s)) / duration
    blend = _smoothstep5(u)
    return float(source_offset_m) * (1.0 - blend) + float(target_offset_m) * blend


def cut_in_phase(times: np.ndarray, trigger_time_s: float, duration_s: float,
                 source_offset_m: float, target_offset_m: float) -> dict[str, np.ndarray]:
    """Execute the lateral controller for one cut-in phase.

    The phase returns only its own lateral signal. Longitudinal motion remains
    owned by the shared actor track and can be changed by a later controller.
    """
    times = np.asarray(times, dtype=float)
    return {
        "lateral_m": lane_change_lateral_profile(
            times, trigger_time_s, duration_s, source_offset_m, target_offset_m),
        "active": times >= float(trigger_time_s),
    }


def speed_recovery_profile(times: np.ndarray, trigger_time_s: float,
                           initial_speed_mps: float, target_speed_mps: float,
                           *, decel_mps2: float = -5.2,
                           brake_duration_s: float = 1.4,
                           recovery_duration_s: float = 4.5,
                           minimum_speed_mps: float = 0.5) -> np.ndarray:
    """Hard-brake, hold briefly, then smoothly recover to target speed.

    The braking ramp is limited by both requested deceleration and duration.
    A short low-speed hold separates the emergency from recovery, which makes
    both phases visible at 10 fps without an instantaneous speed reversal.
    """
    times = np.asarray(times, dtype=float)
    initial = float(np.clip(initial_speed_mps, 0.0, 14.0))
    target = float(np.clip(target_speed_mps, 0.0, 14.0))
    decel = float(np.clip(decel_mps2, -8.0, -0.5))
    brake_duration = max(0.4, float(brake_duration_s))
    hold_duration = max(0.0, float(0.25))
    recovery_duration = max(1.0, float(recovery_duration_s))
    minimum = float(np.clip(initial + decel * brake_duration, minimum_speed_mps, initial))
    out = np.full(len(times), initial, dtype=float)
    for i, now in enumerate(times):
        elapsed = float(now - trigger_time_s)
        if elapsed < 0:
            continue
        if elapsed <= brake_duration:
            u = elapsed / brake_duration
            # A quintic ramp gives zero acceleration at both ends of braking.
            out[i] = initial + (minimum - initial) * _smoothstep5(u)
        elif elapsed <= brake_duration + hold_duration:
            out[i] = minimum
        else:
            u = (elapsed - brake_duration - hold_duration) / recovery_duration
            out[i] = minimum + (target - minimum) * _smoothstep5(u)
    return np.clip(out, 0.0, 14.0)


def integrate_speed_profile(times: np.ndarray, positions: np.ndarray,
                            start_index: int, speeds: np.ndarray,
                            direction: float = 1.0) -> np.ndarray:
    """Integrate speed from an anchor while preserving the earlier path."""
    times = np.asarray(times, dtype=float)
    out = np.asarray(positions, dtype=float).copy()
    speed = np.asarray(speeds, dtype=float)
    if len(out) < 2:
        return out
    start = int(np.clip(start_index, 0, len(out) - 1))
    for i in range(start + 1, len(out)):
        dt = max(0.0, float(times[i] - times[i - 1]))
        out[i] = out[i - 1] + float(direction) * max(0.0, float(speed[i])) * dt
    return out


def apply_speed_phase(times: np.ndarray, positions: np.ndarray, start_index: int,
                      initial_speed_mps: float, target_speed_mps: float,
                      *, trigger_time_s: float, decel_mps2: float = -5.2,
                      brake_duration_s: float = 1.4,
                      recovery_duration_s: float = 4.5,
                      minimum_speed_mps: float = 0.5,
                      direction: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Apply an independent brake/recovery phase to an existing actor track.

    The returned position array retains its already-completed earlier phases;
    the new controller owns speed only from ``start_index`` onward.
    """
    speeds = speed_recovery_profile(
        times, trigger_time_s, initial_speed_mps, target_speed_mps,
        decel_mps2=decel_mps2, brake_duration_s=brake_duration_s,
        recovery_duration_s=recovery_duration_s,
        minimum_speed_mps=minimum_speed_mps)
    composed_positions = integrate_speed_profile(
        times, positions, start_index, speeds, direction=direction)
    return composed_positions, speeds


def smooth_transition(times: np.ndarray, start_time_s: float, duration_s: float,
                      start_value: float, end_value: float) -> np.ndarray:
    """C2 transition shared by intersection, parking, and pedestrian paths."""
    times = np.asarray(times, dtype=float)
    u = (times - float(start_time_s)) / max(float(duration_s), 1e-3)
    return float(start_value) + (float(end_value) - float(start_value)) * _smoothstep5(u)


def intersection_crossing_profile(times: np.ndarray, trigger_time_s: float,
                                  duration_s: float, start_offset_m: float,
                                  end_offset_m: float) -> np.ndarray:
    """Smooth lateral path for a side-road vehicle crossing the main road."""
    return smooth_transition(times, trigger_time_s, max(3.0, duration_s),
                             start_offset_m, end_offset_m)


def intersection_merge_profile(times: np.ndarray, trigger_time_s: float,
                               duration_s: float, side_offset_m: float,
                               lane_offset_m: float) -> np.ndarray:
    """Smooth turn/merge from a side-road approach into one mainline lane."""
    return smooth_transition(times, trigger_time_s, max(4.0, duration_s),
                             side_offset_m, lane_offset_m)


def parking_departure_profile(times: np.ndarray, trigger_time_s: float,
                              start_offset_m: float, lane_offset_m: float,
                              duration_s: float = 6.0) -> np.ndarray:
    """Curb departure followed by a gradual lateral insertion."""
    return smooth_transition(times, trigger_time_s, max(5.0, duration_s),
                             start_offset_m, lane_offset_m)


def pedestrian_crossing_profile(times: np.ndarray, trigger_time_s: float,
                                duration_s: float, start_offset_m: float,
                                end_offset_m: float) -> np.ndarray:
    """Lateral pedestrian crossing signal; speed is encoded by duration."""
    return smooth_transition(times, trigger_time_s, max(2.0, duration_s),
                             start_offset_m, end_offset_m)


def pedestrian_speed(kind: str) -> float:
    """Return a bounded, interpretable speed for a pedestrian behaviour type."""
    return float(PEDESTRIAN_SPEEDS_MPS.get(str(kind).lower(), PEDESTRIAN_SPEEDS_MPS["decisive"]))


def phase_speed_summary(times: np.ndarray, speeds: np.ndarray,
                        trigger_time_s: float) -> dict[str, Any]:
    """Compact measured summary for manifests and audits."""
    mask = np.asarray(times, float) >= float(trigger_time_s)
    values = np.asarray(speeds, float)[mask]
    if not len(values):
        return {"minimum_speed_mps": None, "final_speed_mps": None}
    return {
        "minimum_speed_mps": float(np.min(values)),
        "final_speed_mps": float(values[-1]),
    }
