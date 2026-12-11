"""Bounded co-design using executor facts, before video rendering.

The Director owns the actor script and event parameters. The executor owns
poses, trajectories and collision checks. A rejected candidate is persisted
as diagnostic data rather than released as a scenario.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Callable, Mapping

import numpy as np


EVENT_THREAT_GAP_BOUNDS_M: dict[str, tuple[float, float]] = {
    "lead_vehicle_hard_brake": (3.0, 10.0),
    "left_cutin": (5.0, 12.0),
    "right_cutin": (5.0, 12.0),
    "intersection_merge": (5.0, 12.0),
    "intersection_crossing": (5.0, 12.0),
    "parking_pullout": (3.0, 12.0),
    "lane_drop_complete": (1.0, 15.0),
    "lane_drop_pressure": (1.0, 15.0),
    "lane_drop_yield": (1.0, 15.0),
}

# This is a *pre-event* clearance contract.  It is deliberately separate
# from EVENT_THREAT_GAP_BOUNDS_M: the latter describes the close, visible
# threat after the actor has entered the interaction, while this contract
# describes the space that must exist before another actor is inserted.
NEXT_EVENT_RECOVERY_REQUIREMENTS_M: dict[str, dict[str, float]] = {
    "left_cutin": {"min_ego_front_gap_m": 18.0, "min_recovery_duration_s": 2.5},
    "right_cutin": {"min_ego_front_gap_m": 18.0, "min_recovery_duration_s": 2.5},
    "parking_pullout": {"min_ego_front_gap_m": 20.0, "min_recovery_duration_s": 2.5},
    "intersection_merge": {"min_ego_front_gap_m": 22.0, "min_recovery_duration_s": 3.0},
    "intersection_crossing": {"min_ego_front_gap_m": 18.0, "min_recovery_duration_s": 2.0},
}


def recovery_requirement(event_kind: str, parameters: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the typed precondition for an event that inserts into ego's path."""
    kind = str(event_kind or "")
    base = dict(NEXT_EVENT_RECOVERY_REQUIREMENTS_M.get(kind, {}))
    supplied = parameters.get("recovery_before_event") if isinstance(parameters, Mapping) else None
    if isinstance(supplied, Mapping):
        for key in ("min_ego_front_gap_m", "min_recovery_duration_s"):
            if key in supplied:
                try:
                    base[key] = float(supplied[key])
                except (TypeError, ValueError):
                    pass
    if base:
        base["event_kind"] = kind
        base["front_gap_definition"] = "preceding event actor ahead of ego in the same forward lane when present; otherwise nearest background vehicle; bumper-to-bumper along route"
        base["requires_ego_recovery"] = True
    return base


def build_executor_receipt(report: Mapping[str, Any]) -> dict[str, Any]:
    """Convert executor facts into a typed handoff consumable by Director.

    The receipt contains observations and unmet preconditions, never free-form
    repair instructions.  This keeps the natural-language visual reviewer
    advisory while making the Director/executor boundary machine-checkable.
    """
    events = []
    for item in report.get("event_checks", []) if isinstance(report.get("event_checks"), list) else []:
        if not isinstance(item, Mapping):
            continue
        events.append({
            "event_id": str(item.get("event_id", "")),
            "kind": str(item.get("kind", "")),
            "status": "passed" if item.get("passed") else "needs_revision",
            "task_completed": bool(item.get("task_completed")),
            "completion_mode": item.get("completion_mode", "complete"),
            "geometry": {
                "overlap_free": bool(item.get("overlap_free")),
                "collision_free": bool(item.get("collision_free")),
            },
            "recovery": item.get("recovery_readiness", {}),
            "nearest_distance": item.get("nearest_distance", {}),
            "actual_scope": item.get("scope", {}),
            "failure_reasons": list(item.get("failure_reasons", [])),
        })
    return {
        "schema_version": "executor.receipt.v1",
        "status": "accepted" if report.get("numeric_gate_passed") else "needs_revision",
        "numeric_gate_passed": bool(report.get("numeric_gate_passed")),
        "failed_event_ids": list(report.get("failed_event_ids", [])),
        "events": events,
        "global_geometry": report.get("global_geometry", {}),
        "clearance": report.get("clearance", {}),
        "hard_failures": report.get("hard_failures", []),
        "next_action": "render_or_advance" if report.get("numeric_gate_passed") else "director_revise_and_executor_recompute",
    }


EXECUTOR_REPAIR_PARAMETER_ALLOWLIST = frozenset({
    "relative_time_s", "duration_s", "initial_gap_m", "threat_gap_m",
    "actor_speed_mps", "lead_decel_mps2", "lead_brake_duration_s",
    "ego_reaction_s", "ego_brake_duration_s", "minimum_post_response_gap_m",
    "maneuver_duration_s", "activation_time_s", "actor_start_time_s",
    "release_time_s", "route_s_m", "revised_event_station_route_s_m",
    "event_station_route_s_m", "reserved_event_station_route_s_m",
    "scheduled_activation_time_s", "scheduled_actor_start_time_s",
    "scheduled_relative_time_s", "activation_distance_m", "recovery_duration_s",
    "target_lane_offset_m", "side_sign", "ego_standoff_m", "ego_min_speed_mps",
    "ego_release_time_s", "hold_speed_mps", "hold_duration_s", "completion_mode",
})


def apply_executor_repair(plan: Mapping[str, Any], repair: Mapping[str, Any]) -> dict[str, Any]:
    """Apply a typed executor patch without allowing script/topology rewrites."""
    if not isinstance(repair, Mapping) or str(repair.get("schema_version", "")) != "executor.repair.v1":
        raise ValueError("executor repair must use schema executor.repair.v1")
    if str(repair.get("decision", "repair")).lower() in {"skip", "abort"}:
        return copy.deepcopy(dict(plan))
    patched = copy.deepcopy(dict(plan))
    orchestration = patched.get("orchestration", {})
    graph_events = orchestration.get("events", []) if isinstance(orchestration, Mapping) else []
    detail_events = patched.get("events", [])
    for patch in repair.get("patches", []) if isinstance(repair.get("patches"), list) else []:
        if not isinstance(patch, Mapping):
            continue
        event_id = str(patch.get("event_id", ""))
        targets = [item for item in graph_events if isinstance(item, Mapping)
                   and str(item.get("id")) == event_id]
        targets += [item for item in detail_events if isinstance(item, Mapping)
                    and str(item.get("orchestration_event_id", item.get("event_id"))) == event_id]
        if not targets:
            continue
        updates = patch.get("parameters", patch.get("set", {}))
        if not isinstance(updates, Mapping):
            continue
        for target in targets:
            params = target.setdefault("parameters", {}) if isinstance(target, dict) else {}
            if not isinstance(params, dict):
                params = {}
                if isinstance(target, dict):
                    target["parameters"] = params
            for key, value in updates.items():
                if str(key) not in EXECUTOR_REPAIR_PARAMETER_ALLOWLIST:
                    continue
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(numeric):
                    continue
                # Keep local trajectory repairs bounded and physically usable.
                limits = {
                    "duration_s": (0.5, 15.0), "maneuver_duration_s": (1.0, 12.0),
                    "actor_speed_mps": (0.0, 14.0), "lead_decel_mps2": (-8.0, -0.5),
                    "lead_brake_duration_s": (0.4, 4.0), "ego_reaction_s": (0.1, 2.0),
                    "ego_brake_duration_s": (0.4, 5.0), "threat_gap_m": (3.0, 15.0),
                    "initial_gap_m": (6.0, 40.0), "minimum_post_response_gap_m": (3.0, 20.0),
                    "activation_distance_m": (12.0, 80.0), "recovery_duration_s": (1.0, 10.0),
                    "target_lane_offset_m": (-12.0, 12.0), "side_sign": (-1.0, 1.0),
                    "ego_standoff_m": (2.5, 25.0), "ego_min_speed_mps": (0.0, 8.0),
                    "ego_release_time_s": (0.0, 60.0), "hold_speed_mps": (0.0, 14.0),
                    "hold_duration_s": (0.0, 10.0),
                }
                if key in limits:
                    numeric = max(limits[key][0], min(limits[key][1], numeric))
                params[str(key)] = round(numeric, 4)
                if isinstance(target, dict) and key == "relative_time_s":
                    target["relative_time_s"] = round(numeric, 4)
                if isinstance(target, dict) and key == "scheduled_relative_time_s":
                    target["relative_time_s"] = round(numeric, 4)
                if isinstance(target, dict) and key in {"activation_time_s", "route_s_m", "revised_event_station_route_s_m"}:
                    params[key] = round(numeric, 4)
    patched.setdefault("audit", {})["executor_repair_applied"] = True
    patched["audit"]["executor_repair_reason"] = str(repair.get("reason", "typed executor repair"))
    # Preserve the agent's factual handoff for later Director/Reviewer turns;
    # these fields are advisory and never participate in patch application.
    if isinstance(repair.get("diagnosis"), list):
        patched["audit"]["executor_repair_diagnosis"] = copy.deepcopy(repair["diagnosis"])
    if isinstance(repair.get("verification_targets"), list):
        patched["audit"]["executor_repair_verification_targets"] = copy.deepcopy(
            repair["verification_targets"])
    return patched


class CollaborationRejected(RuntimeError):
    def __init__(self, message: str, history: list[dict[str, Any]]):
        super().__init__(message)
        self.history = history


def bounded_co_design(initial_plan: Mapping[str, Any], *,
                      evaluate: Callable[[dict[str, Any]], tuple[Any, dict[str, Any]]],
                      revise: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
                      max_revisions: int = 1,
                      executor_repair: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None) -> tuple[Any, list[dict[str, Any]]]:
    """Check every event; try Executor AI repair once before Director revision."""
    budget = min(2, max(0, int(max_revisions)))
    plan = copy.deepcopy(dict(initial_plan))
    history: list[dict[str, Any]] = []
    for round_index in range(budget + 1):
        try:
            value, report = evaluate(plan)
        except (ValueError, RuntimeError) as exc:
            value = None
            report = {"schema_version": "executor.event_checks.v1",
                      "hard_failures": [{"type": "compile_failure", "detail": str(exc)}],
                      "needs_revision": True, "event_checks": []}
        record = {"round": round_index, "plan": copy.deepcopy(plan),
                  "executor_report": report}
        history.append(record)
        failed = bool(report.get("needs_revision") or report.get("hard_failures") or value is None)
        if not failed:
            record["decision"] = "accepted_by_executor_gate"
            return value, history

        # Give the current trajectory and typed failures to the Executor AI
        # once before escalating the same failure to Director replanning.
        if executor_repair is not None:
            record["executor_repair_attempted"] = True
            try:
                repaired = executor_repair(copy.deepcopy(plan), report)
                repaired_plan = copy.deepcopy(repaired.get("plan", repaired)) if isinstance(repaired, Mapping) else None
                if repaired_plan is not None and repaired_plan != plan:
                    record["executor_repair"] = copy.deepcopy(repaired.get("receipt", repaired)) if isinstance(repaired, Mapping) else {}
                    plan = repaired_plan
                    try:
                        repair_value, repair_report = evaluate(plan)
                    except (ValueError, RuntimeError) as exc:
                        repair_value = None
                        repair_report = {"schema_version": "executor.event_checks.v1",
                                         "hard_failures": [{"type": "compile_failure", "detail": str(exc)}],
                                         "needs_revision": True, "event_checks": []}
                    repair_record = {"round": len(history), "phase": "executor_ai_repair",
                                     "plan": copy.deepcopy(plan), "executor_report": repair_report}
                    history.append(repair_record)
                    repair_failed = bool(repair_report.get("needs_revision") or repair_report.get("hard_failures") or repair_value is None)
                    if not repair_failed:
                        repair_record["decision"] = "accepted_after_executor_ai_repair"
                        return repair_value, history
                    # Director sees the post-repair facts, not stale facts from
                    # before the Executor AI changed the trajectory.
                    value, report, failed = repair_value, repair_report, repair_failed
            except Exception as exc:
                record["executor_repair_error"] = f"{type(exc).__name__}: {exc}"

        if not report.get("director_revisable", True):
            record["decision"] = "executor_background_failure"
            raise CollaborationRejected("background geometry failed independently of an event; keep opposing flow protected", history)
        if round_index == budget:
            if failed:
                raise CollaborationRejected("executor constraints still fail after bounded co-design", history)
            record["decision"] = "accepted_by_executor_gate"
            return value, history
        try:
            response = revise(copy.deepcopy(plan), report)
        except Exception as exc:
            record["decision"] = "director_request_failed"
            record["request_error"] = f"{type(exc).__name__}: {exc}"
            raise CollaborationRejected("Director feedback request failed", history) from exc
        decision = str(response.get("collaboration_decision", "revise")).lower()
        record["decision"] = decision
        record["director_feedback"] = str(response.get("collaboration_reason", ""))
        if decision == "accept":
            if failed:
                raise CollaborationRejected("Director acceptance cannot override executor geometry failures", history)
            return value, history
        if decision == "abort":
            raise CollaborationRejected("Director could not propose a feasible script", history)
        if decision != "revise":
            raise CollaborationRejected(f"invalid collaboration decision: {decision}", history)
        plan = copy.deepcopy(response)
    raise AssertionError("unreachable")


def _clip_sim(sim: Mapping[str, Any], mask: np.ndarray) -> dict[str, Any]:
    """Slice time axes without slicing fixed map geometry or entity metadata."""
    out = dict(sim)
    for key in ("times", "ego_s", "positions", "headings", "s_history", "speed_history", "ego_speed_history"):
        if key in sim:
            out[key] = np.asarray(sim[key])[mask]
    for key in ("pedestrian_positions", "pedestrian_headings"):
        out[key] = [np.asarray(values)[mask] for values in sim.get(key, [])]
    for key in ("event_tracks", "special_event_tracks"):
        out[key] = [{**track, "s": np.asarray(track["s"])[mask], "lat": np.asarray(track["lat"])[mask]}
                    for track in sim.get(key, [])]
    return out


def _speed_metrics(times: np.ndarray, station: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    speed = np.maximum(0.0, np.gradient(station, times))
    indices = np.flatnonzero(mask & np.isfinite(speed))
    if not len(indices):
        return {"observed": False, "stopped": False, "stop_duration_s": 0.0}
    values = speed[indices]
    baseline = float(speed[max(0, int(indices[0]) - 1)])
    if not np.isfinite(baseline):
        baseline = float(values[0])
    dt = float(np.median(np.diff(times)))
    stopped = values < 0.3
    longest = run = 0
    for value in stopped:
        run = run + 1 if value else 0
        longest = max(longest, run)
    # A deceleration must occur in time order, rather than comparing a
    # post-recovery maximum to an earlier minimum.
    decel = float(max(0.0, baseline - np.min(values)))
    return {"observed": True, "speed_before_mps": round(baseline, 3),
            "min_speed_mps": round(float(np.min(values)), 3),
            "speed_end_mps": round(float(values[-1]), 3),
            "speed_drop_mps": round(decel, 3), "slowed": decel >= 0.5,
            "stopped": bool(np.any(stopped)), "stop_duration_s": round(float(np.sum(stopped) * dt), 3),
            "longest_stop_s": round(longest * dt, 3),
            "recovered": float(values[-1]) >= max(1.0, baseline * 0.65),
            "max_deceleration_mps2": round(float(max(0.0, -np.min(np.gradient(speed, times)[indices]))), 3)}


def _box_distance(pa: np.ndarray, ha: np.ndarray, da: tuple[float, float],
                  pb: np.ndarray, hb: np.ndarray, db: tuple[float, float]) -> float:
    """Exact distance between two oriented vehicle footprints (zero if overlapping)."""
    from closed_loop.simulation.global_base_pipeline import _obb_overlap
    if _obb_overlap(pa, ha, *da, pb, hb, *db):
        return 0.0
    def corners(p, h, dims):
        h = h / max(float(np.linalg.norm(h)), 1e-9)
        side = np.array([-h[1], h[0]])
        return np.array([p + a * dims[0] / 2 * h + b * dims[1] / 2 * side
                         for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
    a, b = corners(pa, ha, da), corners(pb, hb, db)
    def point_edge_distances(points, polygon):
        edge_start = polygon
        edges = np.roll(polygon, -1, axis=0) - polygon
        delta = points[:, None, :] - edge_start[None, :, :]
        fraction = np.clip(np.sum(delta * edges[None, :, :], axis=2) / np.sum(edges * edges, axis=1), 0.0, 1.0)
        return float(np.min(np.linalg.norm(delta - fraction[:, :, None] * edges[None, :, :], axis=2)))
    return min(point_edge_distances(a, b), point_edge_distances(b, a))


def build_event_report(sim: Mapping[str, Any]) -> dict[str, Any]:
    """Check complete event lifecycles and return compact facts, never fixed time windows."""
    from closed_loop.simulation.global_base_pipeline import geometry_quality_audit, ego_pose, effective_bumper_gap_audit
    times = np.asarray(sim["times"], float)
    if len(times) < 2:
        return {"schema_version": "executor.event_checks.v1", "event_checks": [],
                "all_events_passed": False, "numeric_gate_passed": False, "needs_revision": True,
                "hard_failures": [{"type": "insufficient_simulation_samples"}]}
    vehicles = list(sim.get("vehicles", []))
    vehicle_indices = {str(v["id"]): i for i, v in enumerate(vehicles)}
    tracks = [*sim.get("event_tracks", []), *sim.get("special_event_tracks", [])]
    expected = []
    for raw in sim.get("events", []):
        expected.append({"id": str(raw["event_id"]), "kind": raw.get("intent", {}).get("primitive"), "raw": raw})
    for raw in sim.get("special_events", []):
        expected.append({"id": str(raw["id"]), "kind": raw.get("kind"), "raw": raw})
    descriptors = []
    for event in expected:
        match = None
        for track in tracks:
            phases = track.get("event_phases", []) or track.get("phases", [])
            phase = next((p for p in phases if str(p.get("event_id")) == event["id"]), None)
            if phase is not None or str(track.get("event_id")) == event["id"]:
                match = (track, phase or track)
                break
        execution = next((e for e in [*sim.get("event_execution", []), *sim.get("special_event_execution", [])]
                          if str(e.get("id") or e.get("event_id")) in {event["id"], str(event["raw"].get("event_id", ""))}), {})
        track, phase = match if match else ({}, {})
        trigger = float(execution.get("activation_time_s", phase.get("trigger_time_s", 0.0)))
        start = float(execution.get("actor_start_time_s", trigger))
        duration = float(execution.get("duration_s", phase.get("duration_s", 0.0)))
        end = float(phase.get("end_time_s", start + duration))
        params = event["raw"].get("intent", {}).get("parameters", {})
        if event["kind"] == "lead_vehicle_hard_brake" and "end_time_s" not in phase:
            end += float(params.get("lead_recovery_duration_s", 4.5))
        end = max(end, float(execution.get("release_time_s", end)))
        descriptors.append({**event, "track": track, "phase": phase, "execution": execution,
                            "trigger": trigger, "start": start, "end": end})
    descriptors.sort(key=lambda e: e["trigger"])
    event_checks = []
    all_geometry = geometry_quality_audit(dict(sim))
    clearance = effective_bumper_gap_audit(sim)
    event_actor_ids = {str(e["id"]) for e in expected}
    for track in tracks:
        event_actor_ids.add(str(track.get("id", "")))
        if track.get("event_id"):
            event_actor_ids.add(str(track.get("event_id")))
    global_relevant_conflicts = [c for c in all_geometry.get("first_conflicts", [])
                                 if event_actor_ids & {str(x) for x in c.get("actor_ids", [])}]
    global_failures = [{"type": c.get("type", "geometry_conflict"),
                        "actor_ids": c.get("actor_ids", []),
                        "timestamp_s": c.get("timestamp_s")}
                       for c in global_relevant_conflicts]
    ambient_conflicts = [c for c in all_geometry.get("first_conflicts", [])
                         if not event_actor_ids & {str(x) for x in c.get("actor_ids", [])}]
    ego_station = np.asarray(sim["ego_s"], float)
    history = np.asarray(sim["s_history"], float)
    positions = np.asarray(sim["positions"], float)
    headings = np.asarray(sim["headings"], float)

    def _parameters(event: Mapping[str, Any]) -> Mapping[str, Any]:
        raw = event.get("raw", {}) if isinstance(event.get("raw"), Mapping) else {}
        intent = raw.get("intent", {}) if isinstance(raw.get("intent"), Mapping) else {}
        value = intent.get("parameters", raw.get("parameters", {}))
        return value if isinstance(value, Mapping) else {}

    def _front_gap_at(index: int) -> tuple[float | None, str | None]:
        """Nearest ordinary same-lane vehicle ahead of ego."""
        if not len(vehicles) or index < 0 or index >= len(ego_station):
            return None, None
        ego_value = float(ego_station[index])
        ego_lane = sim.get("ego_lane_id")
        candidates: list[tuple[float, str]] = []
        for vi, vehicle in enumerate(vehicles):
            if vi >= history.shape[1] or int(vehicle.get("direction", 1)) != 1:
                continue
            if ego_lane is not None and str(vehicle.get("lane")) != str(ego_lane):
                continue
            value = float(history[index, vi])
            if np.isfinite(value) and value > ego_value:
                app = vehicle.get("appearance", {}) if isinstance(vehicle.get("appearance"), Mapping) else {}
                # Convert centerline separation into bumper-to-bumper gap so
                # the Director's clearance threshold has a physical meaning.
                vehicle_length = float(app.get("length_m", 4.6))
                bumper_gap = value - ego_value - 0.5 * (4.6 + vehicle_length)
                candidates.append((max(0.0, bumper_gap), str(vehicle.get("id", vi))))
        if not candidates:
            return None, None
        return min(candidates, key=lambda pair: pair[0])

    def _preceding_event_gap(index: int, preceding: list[Mapping[str, Any]]) -> tuple[float | None, str | None, str | None]:
        """Prefer the already inserted event actor over background traffic.

        A later pullout/merge must be planned against the actor left by the
        previous event (for example vehicle_A after cut-in -> hard-brake).
        That actor is stored in event_tracks rather than the ordinary lane
        vehicle table, so looking only at vehicles incorrectly reports a far
        background leader as the available slot.
        """
        ego_value = float(ego_station[index])
        ego_offset = float(sim.get("ego_lane_offset", 0.0))
        candidates: list[tuple[float, str, str]] = []
        for prior in reversed(preceding):
            track = prior.get("track", {}) if isinstance(prior, Mapping) else {}
            actor_s = np.asarray(track.get("s", []), float)
            if len(actor_s) != len(times) or index >= len(actor_s) or not np.isfinite(actor_s[index]):
                continue
            actor_lat = np.asarray(track.get("lat", []), float)
            if len(actor_lat) == len(times) and np.isfinite(actor_lat[index]):
                target_lat = float(track.get("target_lat", actor_lat[index]))
                if abs(float(actor_lat[index]) - ego_offset) > 1.8 and abs(target_lat - ego_offset) > 1.8:
                    continue
            gap = float(actor_s[index]) - ego_value - 4.6
            if gap >= 0.0:
                event_id = str(prior.get("id", prior.get("raw", {}).get("event_id", "")))
                actor_id = str(track.get("id", event_id))
                candidates.append((gap, actor_id, event_id))
                break
        if not candidates:
            return None, None, None
        gap, actor_id, event_id = candidates[0]
        return gap, actor_id, event_id
    for ei, event in enumerate(descriptors):
        track = event["track"]
        end = event["end"]
        next_trigger = descriptors[ei + 1]["trigger"] if ei + 1 < len(descriptors) else float(times[-1])
        # Include recovery/continuation through the next event boundary. The
        # segment length follows the execution, never a fixed second count.
        scope_end = min(float(times[-1]), max(end, next_trigger))
        mask = (times >= event["trigger"]) & (times <= scope_end)
        if np.sum(mask) < 2:
            mask = np.zeros(len(times), dtype=bool)
            index = min(int(np.searchsorted(times, event["trigger"])), len(times) - 1)
            mask[max(0, index - 1):index + 1] = True
        geometry = geometry_quality_audit(_clip_sim(sim, mask))
        relevant_ids = {str(event["id"]), str(track.get("id", event["id"]))}
        relevant_conflicts = [c for c in geometry.get("first_conflicts", [])
                              if relevant_ids & {str(x) for x in c.get("actor_ids", [])}]
        failures = sorted({str(c.get("type", "geometry_conflict"))
                           for c in relevant_conflicts})
        completed = bool(track) and event["execution"].get("status", "executed") == "executed" and end <= float(times[-1]) + 0.11
        actor_id = str(track.get("id", event["id"]))
        actor_s = np.asarray(track.get("s", []), float)
        actor_lat = np.asarray(track.get("lat", []), float)
        actor_metrics = _speed_metrics(times, actor_s, mask) if len(actor_s) == len(times) else {"observed": False}
        ego_metrics = _speed_metrics(times, ego_station, mask)
        parameters = _parameters(event)
        single_core_conflict = bool(parameters.get("single_core_conflict"))
        pressure_only = str(parameters.get("completion_mode", track.get("completion_mode", "complete"))).lower() == "pressure_only"
        if completed and event["kind"] in {"left_cutin", "right_cutin", "parking_pullout", "intersection_merge", "pedestrian_crossing", "lane_drop_complete"}:
            target = float(track.get("target_lat", actor_lat[-1]))
            last = min(int(np.searchsorted(times, min(end, float(times[-1])))), len(times) - 1)
            completed = np.isfinite(actor_lat[last]) and abs(float(actor_lat[last]) - target) <= 0.5
        if not completed:
            failures.append("task_not_completed")
        if sim.get("numeric_execution") and event["kind"] in {"left_cutin", "right_cutin"}:
            source = float(track.get("source_lat", sim.get("ego_lane_offset", 0.0)))
            ego_lat = float(sim.get("ego_lane_offset", 0.0))
            if abs(source - ego_lat) < 2.5:
                failures.append("cutin_source_is_not_adjacent")
            if len(actor_lat) == len(times):
                displacement = float(np.max(np.abs(actor_lat - source)))
                if pressure_only and displacement < 0.5:
                    failures.append("pressure_attempt_not_observable")
                elif not pressure_only and displacement < 2.5:
                    failures.append("cutin_lateral_maneuver_missing")
        if event["kind"] == "lead_vehicle_hard_brake":
            # The primitive name is retained for compatibility, but the
            # front-side pressure contract can intentionally request a mild
            # front pressure (for example a 0.7 m/s smooth reduction).  The
            # gate must follow the typed contract instead of treating every
            # instance as a hard-brake event.
            expected_drop = None
            for key in ("speed_drop_mps", "target_speed_drop_mps"):
                if key in parameters:
                    try:
                        expected_drop = float(parameters[key])
                        break
                    except (TypeError, ValueError):
                        pass
            pressure_level = str(parameters.get("pressure_level", "")).lower()
            subtype = str(event.get("raw", {}).get("subtype", "")).lower()
            mild_front_pressure = pressure_level == "mild" or "mild" in subtype or (
                expected_drop is not None and expected_drop < 1.0
            )
            min_drop = 0.5 if mild_front_pressure else 1.0
            failure_name = "mild_front_pressure_actor_did_not_decelerate" if mild_front_pressure else "hard_brake_actor_did_not_decelerate"
            if actor_metrics.get("speed_drop_mps", 0.0) < min_drop:
                failures.append(failure_name)
        if event["kind"] == "parking_pullout" and ego_metrics["longest_stop_s"] > 3.0:
            failures.append("parking_pullout_ego_stop_exceeded_3s")
        if event["kind"] == "lead_vehicle_hard_brake" and not actor_metrics.get("recovered", False):
            failures.append("braking_actor_did_not_recover")

        # Lane-drop competition has three explicit behaviors on the same
        # disappearing source lane.  Complete requires a full lateral move;
        # pressure-only requires visible approach without occupying ego's
        # lane; yield requires a measurable speed concession or ego passing
        # ahead while the actor remains in its source lane.
        if event["kind"] in {"lane_drop_complete", "lane_drop_pressure", "lane_drop_yield"}:
            behavior = str(parameters.get("behavior", event["kind"].replace("lane_drop_", ""))).lower()
            source = float(track.get("source_lat", sim.get("ego_lane_offset", 0.0)))
            target = float(track.get("target_lat", source))
            if behavior == "complete" and len(actor_lat) == len(times):
                last = min(int(np.searchsorted(times, min(end, float(times[-1])))), len(times) - 1)
                if not np.isfinite(actor_lat[last]) or abs(float(actor_lat[last]) - float(sim.get("ego_lane_offset", 0.0))) > 0.6:
                    failures.append("lane_drop_complete_merge_missing")
            elif behavior == "pressure_only" and len(actor_lat) == len(times):
                if float(np.max(np.abs(actor_lat - source))) < 0.45:
                    failures.append("lane_drop_pressure_not_observable")
                if np.min(np.abs(actor_lat - float(sim.get("ego_lane_offset", 0.0)))) < 2.0:
                    failures.append("lane_drop_pressure_occupied_ego_lane")
            elif behavior == "yield":
                speed_drop = float(actor_metrics.get("speed_drop_mps", 0.0)) if actor_metrics.get("observed") else 0.0
                passed = False
                if len(actor_s) == len(times):
                    passed = bool(np.any(mask & ((ego_station - actor_s) > 2.0)))
                if speed_drop < 0.4 and not passed:
                    failures.append("lane_drop_yield_not_observable")
                if not passed:
                    failures.append("lane_drop_yield_ego_has_not_passed")
                if len(actor_lat) == len(times) and np.max(np.abs(actor_lat-source)) > 0.3:
                    failures.append("lane_drop_yield_left_source_lane")

        # Before any new actor is inserted into ego's lane, require a real
        # recovery window and enough space in front of ego for the actor's
        # body plus a buffer.  This prevents the old failure mode where a
        # later pullout was technically collision-free only because it was
        # compressed into the final frames of the clip.
        requirement = None if single_core_conflict else recovery_requirement(event["kind"], parameters)
        recovery_readiness: dict[str, Any] = {}
        if requirement:
            trigger_index = int(np.clip(np.searchsorted(times, event["trigger"]), 0, len(times) - 1))
            sample_index = max(0, trigger_index - int(round(float(requirement["min_recovery_duration_s"]) / max(np.median(np.diff(times)), 1e-3))))
            preceding_gap, preceding_actor, preceding_event_id = _preceding_event_gap(
                sample_index, descriptors[:ei])
            if preceding_gap is not None:
                front_gap, front_actor = preceding_gap, preceding_actor
                front_gap_source = "preceding_event_actor"
            else:
                front_gap, front_actor = _front_gap_at(sample_index)
                front_gap_source = "background_front_vehicle" if front_gap is not None else "open_road"
            recovery_readiness = {
                "required": True,
                "min_ego_front_gap_m": float(requirement["min_ego_front_gap_m"]),
                "min_recovery_duration_s": float(requirement["min_recovery_duration_s"]),
                "observed_front_gap_m": round(front_gap, 3) if front_gap is not None else None,
                "front_actor_id": front_actor,
                "front_gap_source": front_gap_source,
                "preceding_event_id": preceding_event_id,
                "ego_speed_at_activation_mps": round(float(np.gradient(ego_station, times)[trigger_index]), 3),
                "ego_recovered_before_event": bool(ego_metrics.get("recovered", False)),
                "ready": bool(front_gap is None or front_gap >= float(requirement["min_ego_front_gap_m"])),
                "front_gap_definition": requirement["front_gap_definition"],
            }
            # An empty road is already an adequate insertion slot.  A nearby
            # lead vehicle, however, must leave the explicit clearance.
            if front_gap is not None and front_gap < float(requirement["min_ego_front_gap_m"]):
                failures.append("next_event_front_gap_insufficient")
        if len(actor_s) == len(times):
            forward_progress = np.asarray(track.get('path_progress', actor_s),float)
            finite_indices = np.flatnonzero(mask & np.isfinite(forward_progress))
            if np.any(np.diff(forward_progress[finite_indices]) < -1e-3):
                failures.append("event_actor_moves_backwards")
        forward_gap = np.asarray(actor_s, float) - ego_station if len(actor_s) == len(times) else np.asarray([])
        forward_mask = mask if len(actor_s) == len(times) else np.zeros(0, dtype=bool)
        if (event["kind"] in {"lane_drop_complete", "lane_drop_pressure", "lane_drop_yield"}
                or (pressure_only and (sim.get('numeric_execution') or {}).get('composition'))):
            # Threat is measured during the requested maneuver, not during
            # the later concession/recovery after a pressure-only attempt.
            forward_mask = forward_mask & (times <= end)
        forward_values = forward_gap[forward_mask & np.isfinite(forward_gap) & (forward_gap >= 0.0)]
        min_forward_gap = float(np.min(forward_values)) if len(forward_values) else None
        threat_bounds = EVENT_THREAT_GAP_BOUNDS_M.get(str(event["kind"]))
        numeric_bounds = (sim.get('numeric_execution') or {}).get('threat_gap_bounds_m')
        if isinstance(numeric_bounds, (list, tuple)) and len(numeric_bounds) == 2:
            threat_bounds = tuple(float(x) for x in numeric_bounds)
        if threat_bounds is not None and event["kind"] != "lane_drop_yield":
            lower_gap, upper_gap = threat_bounds
            if min_forward_gap is None:
                failures.append("event_vehicle_not_ahead_of_ego")
            elif min_forward_gap < lower_gap:
                failures.append("event_threat_gap_below_safe_lower_bound")
            elif min_forward_gap > upper_gap + 1e-3:
                failures.append("event_threat_gap_above_perceptible_upper_bound")
        # Clearance is measured from footprints and includes ego, nearby
        # background traffic, and pedestrians. It is independent of the old
        # longitudinal gap counter, which treats close same-lane cars as a
        # collision even when their bodies do not overlap.
        vi = vehicle_indices.get(actor_id)
        pi = next((i for i, p in enumerate(sim.get("pedestrians", [])) if str(p.get("id")) == actor_id), None)
        nearest_body = float("inf")
        nearest_ego = float("inf")
        nearest_actor = None
        nearest_time = None
        for ti in np.flatnonzero(mask):
            if vi is not None:
                p, h = positions[ti, vi], headings[ti, vi]
                app = vehicles[vi].get("appearance", {})
                dims = (float(app.get("length_m", 4.6)), float(app.get("width_m", 1.9)))
            elif pi is not None:
                p, h = sim["pedestrian_positions"][pi][ti], sim["pedestrian_headings"][pi][ti]
                pedestrian = sim["pedestrians"][pi]
                dims = (float(pedestrian.get("body_length_m", 0.68)), float(pedestrian.get("body_width_m", 0.42)))
            else:
                continue
            if not np.isfinite(p).all() or not np.isfinite(h).all():
                continue
            ep, eh = ego_pose(sim["route"], sim["route_s"], ego_station[ti], sim.get("ego_lane_offset", 0.0))
            ego_distance = _box_distance(p, h, dims, ep, eh, (4.6, 1.9))
            nearest_ego = min(nearest_ego, ego_distance)
            if ego_distance < nearest_body:
                nearest_body, nearest_actor, nearest_time = ego_distance, "ego", float(times[ti])
            for oi, other in enumerate(vehicles):
                if oi == vi or not np.isfinite(positions[ti, oi]).all():
                    continue
                app = other.get("appearance", {})
                other_dims = (float(app.get("length_m", 4.6)), float(app.get("width_m", 1.9)))
                # Circumscribed circles give a lower bound, allowing exact
                # polygon-distance checks only when the minimum can improve.
                bound = np.linalg.norm(p - positions[ti, oi]) - np.linalg.norm(dims) / 2 - np.linalg.norm(other_dims) / 2
                if bound >= nearest_body:
                    continue
                distance = _box_distance(p, h, dims, positions[ti, oi], headings[ti, oi], other_dims)
                if distance < nearest_body:
                    nearest_body, nearest_actor, nearest_time = distance, str(other["id"]), float(times[ti])
        source_gap = float("inf")
        blocker = None
        if track.get("source_lat") is not None and event["kind"] in {"left_cutin", "right_cutin"}:
            source = float(track["source_lat"])
            approach = (times >= event["trigger"]) & (times <= event["start"] + float(event["phase"].get("duration_s", 0.0))) & (np.abs(actor_lat - source) < 1.4)
            for oi, other in enumerate(vehicles):
                if oi == vi or int(other.get("direction", 1)) != 1 or abs(float(other.get("offset", 0.0)) - source) >= 1.4:
                    continue
                gap = history[:, oi] - actor_s
                finite = approach & np.isfinite(gap) & (gap >= 0.0)
                if np.any(finite) and float(np.min(gap[finite])) < source_gap:
                    source_gap, blocker = float(np.min(gap[finite])), str(other["id"])
            source_blocked = bool(np.isfinite(source_gap) and source_gap < 8.0)
        else:
            source_blocked = False
        opposing = [r for r in sim.get("affected_reactions", [])
                    if str(r.get("event_id")) in {event["id"], str(event["raw"].get("orchestration_event_id", ""))}
                    and str(r.get("vehicle_id")) in vehicle_indices
                    and int(vehicles[vehicle_indices[str(r["vehicle_id"]) ]].get("direction", 1)) < 0]
        opposing_flow_modified = bool(
            event["kind"] in {"left_cutin", "right_cutin", "intersection_merge", "parking_pullout"}
            and opposing
        )
        pedestrian_feedback: dict[str, Any] = {}
        if event["kind"] == "pedestrian_crossing" and pi is not None and len(actor_lat) == len(times):
            # A pedestrian's route station is fixed while the lateral track
            # crosses the roadway.  When it overlaps ego, report the exact
            # entry frame and a concrete station-forward repair for Director.
            ego_lane_offset = float(sim.get("ego_lane_offset", 0.0))
            in_ego_lane = np.isfinite(actor_lat) & (np.abs(actor_lat - ego_lane_offset) <= 1.4)
            conflict_candidates = np.flatnonzero(mask & in_ego_lane)
            conflict_index = None
            ego_ped_conflict = any(
                "ego" in {str(x) for x in c.get("actor_ids", [])}
                and actor_id in {str(x) for x in c.get("actor_ids", [])}
                for c in relevant_conflicts)
            if relevant_conflicts and ego_ped_conflict:
                timestamps = [float(c.get("timestamp_s", times[0])) for c in relevant_conflicts]
                conflict_index = int(np.clip(np.searchsorted(times, min(timestamps)), 0, len(times) - 1))
            elif not relevant_conflicts and len(conflict_candidates):
                conflict_index = int(conflict_candidates[0])
            if conflict_index is not None:
                ego_at_entry = float(ego_station[conflict_index])
                current_station = float(event["execution"].get("route_s_m", track.get("route_s_m", actor_s[conflict_index] if np.isfinite(actor_s[conflict_index]) else ego_at_entry)))
                crossing_duration = float(event["execution"].get("duration_s", event["phase"].get("duration_s", 0.0)))
                ego_speed_at_entry = max(0.5, float(ego_metrics.get("speed_before_mps", 0.0)))
                ego_travel_during_crossing = ego_speed_at_entry * min(max(crossing_duration, 1.0), 5.0)
                safety_margin = 20.0
                required_station = ego_at_entry + safety_margin + 0.35 * ego_travel_during_crossing
                revised_station = max(current_station + 18.0, required_station)
                route_length = float(np.asarray(sim.get("route_s", [revised_station]), float)[-1])
                revised_station = min(revised_station, max(current_station + 8.0, route_length - 25.0))
                pedestrian_feedback = {
                    "conflict_time_s": round(float(times[conflict_index]), 3),
                    "ego_route_s_at_conflict_m": round(ego_at_entry, 3),
                    "pedestrian_station_s_m": round(current_station, 3),
                    "minimum_forward_gap_m": round(float(current_station - ego_at_entry), 3),
                    "pedestrian_conflict_lane": "ego_forward_lane",
                    "overlap_detected": bool(ego_ped_conflict),
                    "failure_reason": ("pedestrian_entered_ego_lane_before_ego_cleared"
                                       if ego_ped_conflict else "none_geometry_clearance_preserved"),
                    "recommended_station_shift_m": round(max(0.0, revised_station - current_station), 3),
                    "revised_station_s_m": round(revised_station, 3),
                    "expected_forward_gap_after_revision_m": round(max(0.0, revised_station - ego_at_entry), 3),
                }
                if ego_ped_conflict:
                    failures.append("pedestrian_entered_ego_lane_before_ego_cleared")
        event_checks.append({"event_id": event["id"], "orchestration_event_id": event["raw"].get("orchestration_event_id", event["id"]),
                             "kind": event["kind"], "actor_id": actor_id, "task_completed": bool(completed),
                             "behavior": parameters.get("behavior"), "source_lane_id": parameters.get("source_lane_id"),
                             "completion_mode": "pressure_only" if pressure_only else "complete",
                             "overlap_free": not relevant_conflicts,
                             "collision_free": not relevant_conflicts,
                             "geometry": geometry, "ego": ego_metrics, "actor": actor_metrics,
                             "nearest_distance": {"along_route_forward_min_m": round(min_forward_gap, 3) if min_forward_gap is not None else None,
                                                  "actor_route_s_m": round(float(actor_s[int(np.clip(np.searchsorted(times, event["trigger"]), 0, len(times) - 1))]), 3) if len(actor_s) == len(times) and np.isfinite(actor_s[int(np.clip(np.searchsorted(times, event["trigger"]), 0, len(times) - 1))]) else None,
                                                  "along_route_bounds_m": list(threat_bounds) if threat_bounds else None,
                                                  "body_clearance_m": round(nearest_body, 3) if np.isfinite(nearest_body) else None,
                                                  "ego_body_clearance_m": round(nearest_ego, 3) if np.isfinite(nearest_ego) else None,
                                                  "actor_id": nearest_actor, "timestamp_s": nearest_time},
                             "source_lane_forward_gap_m": round(source_gap, 3) if np.isfinite(source_gap) else None,
                             "source_lane_blocker_id": blocker,
                             "recovery_readiness": recovery_readiness,
                             "pedestrian_conflict_feedback": pedestrian_feedback,
                             "advisories": {
                                 "source_lane_forward_corridor_blocked": source_blocked,
                                 "opposing_flow_modified": opposing_flow_modified,
                             },
                             "scope": {"activation_time_s": event["trigger"], "actor_start_time_s": event["start"],
                                       "required_end_time_s": end, "checked_end_time_s": scope_end},
                             "failure_reasons": failures, "passed": not failures})
    failed = [e for e in event_checks if not e["passed"]]
    full_clip_failures = [{"type": key, "count": value, "scope": "full_clip"}
                          for key, value in all_geometry.items()
                          if key.endswith("_count") and value]
    render_allowed = not failed and not full_clip_failures
    report = {"schema_version": "executor.event_checks.v1", "event_checks": event_checks,
            "failed_event_ids": [e["event_id"] for e in failed],
            "all_events_passed": not failed,
            "numeric_gate_passed": render_allowed,
            "needs_revision": not render_allowed,
            "director_revisable": bool(failed),
            "hard_failures": [*full_clip_failures, *global_failures,
                              *[{"event_id": e["event_id"], "reasons": e["failure_reasons"]} for e in failed]],
            "global_geometry": all_geometry,
            "clearance": clearance,
            "ambient_conflicts": ambient_conflicts,
            "check_scope": "complete event activation, maneuver, recovery and continuation; full-clip overlap guard",
            "render_allowed": render_allowed}
    report["executor_receipt"] = build_executor_receipt(report)
    return report
