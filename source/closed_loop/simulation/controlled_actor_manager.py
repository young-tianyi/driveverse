"""Apply Solver ownership while preserving the baseline roster and geometry."""
from __future__ import annotations
import copy
from typing import Any, Mapping
import numpy as np
from closed_loop.simulation.trajectory_realizer import realize_command


def apply_solver_execution(baseline: Mapping[str, Any], execution: Mapping[str, Any], events):
    from closed_loop.simulation.global_base_pipeline import route_pose, effective_bumper_gap_audit
    if execution.get('schema_version') != 'solver.numeric_execution.v1':
        raise ValueError('invalid numeric execution schema')
    sim = copy.deepcopy(dict(baseline))
    times = np.asarray(sim['times'], float)
    lookup = {str(v['id']): i for i, v in enumerate(sim['vehicles'])}
    commands = list(execution.get('actor_commands', []))
    ego_control = execution.get('ego_control')
    if isinstance(ego_control, Mapping):
        ego_cmd = {'initial_state': {'route_s_m': float(sim['ego_s'][0]), 'lateral_m': float(sim.get('ego_lane_offset', 0.0)), 'speed_mps': float(sim['ego_speed_history'][0])},
                    'speed_windows': list(ego_control.get('speed_windows', [])), 'lateral_windows': []}
        ego_arrays = realize_command(ego_cmd, times)
        sim['ego_s'] = ego_arrays['s']
        sim['ego_speed_history'] = ego_arrays['speed']
        stopped = ego_arrays['speed'] <= 1.0
        run = longest = 0
        for value in stopped:
            run = run + 1 if value else 0
            longest = max(longest, run)
        sim['ego_stop_metrics'] = {'minimum_speed_mps':float(np.min(ego_arrays['speed'])),
            'longest_stop_s':longest * float(np.median(np.diff(times))),
            'total_stopped_s':float(np.sum(stopped)) * float(np.median(np.diff(times))),'segments':[]}
    ids = [str(c['actor_id']) for c in commands]
    if len(ids) != len(set(ids)):
        raise ValueError('Solver commands must bind unique physical actors')
    sim['event_tracks'] = []
    sim['event_execution'] = []
    sim['affected_reactions'] = []
    sim['solver_control_receipts'] = []
    for command in commands:
        actor_id = str(command['actor_id'])
        if actor_id not in lookup:
            raise ValueError(f'Solver actor missing from baseline: {actor_id}')
        vi = lookup[actor_id]; actor = sim['vehicles'][vi]
        if int(actor.get('direction', 1)) != 1:
            raise ValueError('same-direction conflict cannot control opposing traffic')
        arrays = realize_command(command, times)
        sim['s_history'][:, vi] = arrays['s']
        sim['speed_history'][:, vi] = arrays['speed']
        for k in range(len(times)):
            p, tangent = route_pose(sim['route'], sim['route_s'], arrays['s'][k])
            normal = np.array([-tangent[1], tangent[0]])
            sim['positions'][k, vi] = p + normal * arrays['lat'][k]
        motion = np.gradient(sim['positions'][:, vi].astype(float), times, axis=0)
        norms = np.linalg.norm(motion, axis=1)
        # Keep the rendered body orientation consistent with the realized
        # trajectory.  Path geometry may diverge from the road tangent (for
        # example, a junction left turn), so use its explicit heading when it
        # is available; otherwise derive heading from finite-difference
        # motion as the legacy executor did.
        if command.get('path_geometry'):
            sim['headings'][:, vi] = arrays['path_heading']
        else:
            sim['headings'][:, vi] = motion / np.maximum(norms[:, None], 1e-9)
            # Idle parked vehicles still have a body orientation. Preserve
            # the measured initial heading, then the last moving heading.
            idle = norms < 1e-6
            if idle.any():
                last_heading = np.asarray(baseline['headings'][0, vi], float)
                for k in range(len(times)):
                    if idle[k]: sim['headings'][k, vi] = last_heading
                    else: last_heading = sim['headings'][k, vi].copy()
        actor.update(controlled=True, solver_controlled=True, director_controlled=True,
                     control_source='solver_numeric_execution', solver_role=command['role'])
        receipt = {'actor_id': actor_id, 'role': command['role'], 'initial_state': command['initial_state'],
                   'speed_windows': command.get('speed_windows', []),
                   'parameters_honored': True, 'posthoc_position_corrections': 0,
                   'max_accel_mps2': float(np.max(np.abs(arrays.get('physical_acceleration',arrays['acceleration'])))),
                   'max_jerk_mps3': float(np.max(np.abs(arrays.get('physical_jerk',arrays['jerk']))))}
        sim['solver_control_receipts'].append(receipt)
        if command['role'] == 'event_actor':
            event_id = command['event_id']; start = float(command['start_time_s'])
            duration = float(command['duration_s'])
            phase = {'event_id': event_id, 'primitive': command['primitive'], 'actor_id': actor_id,
                     'trigger_time_s': start, 'duration_s': duration, 'end_time_s': start + duration,
                     'controller': 'solver_trajectory_realizer'}
            track = {'id': actor_id, 'event_id': event_id, **arrays,
                     'visible': np.ones(len(times), bool), 'controlled': True, 'director_controlled': True,
                     'source_lat': float(command['initial_state']['lateral_m']),
                     'target_lat': float(command['completion_lateral_m']),
                     'completion_mode': command['completion_mode'], 'resolved_side': command['primitive'],
                     'lateral_phase_policy': command.get('lateral_phase_policy', 'monotonic'),
                     'lateral_windows': copy.deepcopy(command.get('lateral_windows', [])),
                     'path_geometry': copy.deepcopy(command.get('path_geometry')),
                     'trigger_time_s': start, 'duration_s': duration, 'event_ids': [event_id],
                     'event_phases': [phase], 'phases': [phase], 'reserved_vehicle_index': vi}
            actor['event_id'] = event_id
            sim['event_tracks'].append(track)
            tangent_errors = []
            for k in range(len(times)):
                tangent = route_pose(sim['route'], sim['route_s'], arrays['s'][k])[1]
                if command.get('path_geometry'):
                    normal=np.array([-tangent[1],tangent[0]])
                    path_heading=arrays['path_heading'][k]
                    tangent=tangent*path_heading[0]+normal*path_heading[1]
                heading = sim['headings'][k, vi]
                tangent_errors.append(abs(np.degrees(np.arctan2(np.cross(tangent, heading), np.dot(tangent, heading)))))
            sim['event_execution'].append({k: track[k] for k in ('id', 'event_id', 'source_lat', 'target_lat', 'completion_mode', 'resolved_side', 'trigger_time_s', 'duration_s', 'event_phases')} | {
                'status': 'executed', 'lateral_delta_m': float(np.ptp(arrays['lat'])),
                'max_lateral_step_m': float(np.max(np.abs(np.diff(arrays['lat'])))),
                'max_lateral_speed_mps': float(np.max(np.abs(np.gradient(arrays['lat'], times)))),
                'max_body_yaw_error_deg': float(max(tangent_errors))})
        else:
            sim['affected_reactions'].append({'vehicle_id': actor_id, 'vehicle_index': vi,
                'role': 'solver_controlled_background_actor', 'action': 'speed_profile',
                'reason': command.get('reason', ''), 'trigger_time_s': 0.0,
                'duration_s': float(times[-1]), 'control_source': 'solver'})
    sim['events'] = list(events or [])
    sim['numeric_execution'] = copy.deepcopy(execution)
    if execution.get('composition_receipt'):
        sim['composition_receipt'] = copy.deepcopy(execution['composition_receipt'])
    sim['gap_audit'] = effective_bumper_gap_audit(sim)
    sim['min_gap_m'] = sim['gap_audit']['min_gap_m']
    return sim
