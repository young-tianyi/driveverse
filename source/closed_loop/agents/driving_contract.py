"""Dependency-free JSON contract at the driving-agent/environment boundary."""
from __future__ import annotations

import math
from typing import Mapping

OBSERVATION_SCHEMA = "driving.observation.v1"
ACTION_SCHEMA = "driving.action.v1"
INTERFACE_SCHEMA = "driving.interface.v1"


def normalize_agent_action(action, *, expected_observation_id=None, control_period_s=.1,
                           max_accel_mps2=4., max_brake_mps2=8., max_lateral_speed_mps=1.2,
                           require_envelope=False):
    """Validate before mutation; all callers share these timing/unit rules.

    A step holds one action for exactly control_period_s. valid_for_s is a
    confirmation of that duration, not a request to advance by a different dt.
    Physical bounds are clamped; schema, stale IDs and duration mismatches fail.
    """
    if not isinstance(action, Mapping):
        raise ValueError("action must be a JSON object")
    allowed = {"schema_version", "observation_id", "action_id", "valid_for_s",
               "acceleration_mps2", "lateral_speed_mps"}
    if set(action) - allowed:
        raise ValueError(f"unknown action fields: {sorted(set(action) - allowed)}")
    if require_envelope:
        missing = {"schema_version", "observation_id", "acceleration_mps2", "lateral_speed_mps", "valid_for_s"} - set(action)
        if missing:
            raise ValueError(f"missing action fields: {sorted(missing)}")
    if action.get("schema_version", ACTION_SCHEMA) != ACTION_SCHEMA:
        raise ValueError("unsupported action schema")
    if "observation_id" in action or require_envelope:
        observation_id = action.get("observation_id")
        if not isinstance(observation_id, str) or observation_id != expected_observation_id:
            raise ValueError("action references a stale or missing observation_id")
    if "action_id" in action and not isinstance(action["action_id"], str):
        raise ValueError("action_id must be a string")

    def number(name, default):
        value = action.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"action.{name} must be a JSON number")
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError(f"action.{name} must be finite") from exc
        if not math.isfinite(value):
            raise ValueError(f"action.{name} must be finite")
        return value

    duration = number("valid_for_s", control_period_s)
    if not math.isclose(duration, control_period_s, rel_tol=0., abs_tol=1e-9):
        raise ValueError("valid_for_s must equal the configured control_period_s")
    acceleration = number("acceleration_mps2", 0.)
    lateral = number("lateral_speed_mps", 0.)
    return {"schema_version": ACTION_SCHEMA, "observation_id": expected_observation_id,
            "action_id": action.get("action_id", ""), "valid_for_s": float(control_period_s),
            "acceleration_mps2": min(max_accel_mps2, max(-max_brake_mps2, acceleration)),
            "lateral_speed_mps": min(max_lateral_speed_mps, max(-max_lateral_speed_mps, lateral))}
