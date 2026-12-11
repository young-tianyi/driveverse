"""Score executed rollouts under the archived DriveVerse Table 2 protocol.

Derived from evaluate_online_top110.py, evaluate_top50_original.py and
impact_metric.py in the DriveVerse authors' 2026-11-15 metrics archive.
"""

import numpy as np
from scipy.signal import savgol_filter

from closed_loop.evaluation.paper_scores import number, rollout_scores

PROTOCOL = 'driveverse.paper-top90.20261115'

COMFORT_BOUNDS = {
    'longitudinal_acceleration_mps2': (-4.05, 2.40),
    'lateral_acceleration_mps2': (-4.89, 4.89),
    'yaw_rate_radps': (-.95, .95),
    'yaw_acceleration_radps2': (-1.93, 1.93),
    'longitudinal_jerk_mps3': (-4.13, 4.13),
    'jerk_magnitude_mps3': (-8.37, 8.37),
}


def _trajectory(rows, *, minimum=2):
    times = np.asarray([number(row['time_s'], 'time_s') for row in rows])
    progress = np.asarray([number(row['ego']['route_s_m'], 'route_s_m') for row in rows])
    if len(times) < minimum or times[0] < 0 or np.any(np.diff(times) <= 0):
        raise ValueError(f'expected at least {minimum} strictly increasing executed timestamps')
    return times, progress


def _comfortable(acceleration, heading, yaw_rate):
    def smooth(x):
        return savgol_filter(x, 7, 2, axis=0)

    def derivative(x):
        return savgol_filter(x, 7, 2, deriv=1, delta=.05, axis=0)

    left = np.c_[-heading[:, 1], heading[:, 0]]
    lon = smooth(np.sum(acceleration * heading, axis=1))
    values = (lon, smooth(np.sum(acceleration * left, axis=1)), smooth(yaw_rate),
              derivative(yaw_rate), derivative(lon),
              np.linalg.norm(derivative(smooth(acceleration)), axis=1))
    return all(np.all((low < value) & (value < high))
               for value, (low, high) in zip(values, COMFORT_BOUNDS.values()))


def comfort(records, start, end, *, contact):
    """Return comfortable block count, total block count, and any missing reason."""
    selected = [row for row in records if row['time_s'] >= start - 1e-8 and
                (row['time_s'] < end - 1e-8 if contact else row['time_s'] <= end + 1e-8)]
    if len(selected) < 3:
        return 0, 0, 'fewer_than_three_precontact_native_samples'
    t = np.asarray([row['time_s'] for row in selected], dtype=float)
    heading = np.asarray([row['ego']['heading_xy'] for row in selected], dtype=float)
    speed = np.asarray([number(row['ego']['speed_mps'], 'speed_mps') for row in selected])
    if heading.shape != (len(t), 2) or not np.allclose(np.linalg.norm(heading, axis=1), 1, atol=1e-5):
        raise ValueError('comfort needs unit XY headings')
    yaw = np.unwrap(np.arctan2(heading[:, 1], heading[:, 0]))
    acceleration = np.gradient(speed[:, None] * heading, t, axis=0, edge_order=2)
    yaw_rate = np.gradient(yaw, t, edge_order=2)
    grid = start + np.arange(int(np.floor((t[-1] - start) * 20 + 1e-6)) + 1) / 20
    grid = grid[(grid >= t[0] - 1e-8) & (grid <= t[-1] + 1e-8)]
    blocks = len(grid) // 20
    if not blocks:
        return 0, 0, 'no_complete_one_second_comfort_block'
    a = np.column_stack([np.interp(grid, t, acceleration[:, axis]) for axis in (0, 1)])
    y = np.interp(grid, t, yaw)
    h = np.c_[np.cos(y), np.sin(y)]
    w = np.interp(grid, t, yaw_rate)
    return sum(_comfortable(a[i:i+20], h[i:i+20], w[i:i+20])
               for i in range(0, blocks * 20, 20)), blocks, None


def impact_velocity(records, index, contact, evidence):
    """Use the native motion segment ending at or just after first contact."""
    actor_id = contact['other_actor_id'] if contact.get('actor_id') == 'ego' else contact['actor_id']
    if not evidence or evidence['actor_id'] != actor_id or abs(
            number(evidence['contact_s'], 'contact_s') - contact['time_s']) > 1e-8:
        raise ValueError('missing motion evidence for first Ego contact')
    pair = evidence['records']
    if index < 1 or len(pair) != 2:
        raise ValueError('first contact has no preceding native motion segment')
    native = records[index-1:index+1]
    if any(abs(number(a['time_s'], 'time_s') - b['time_s']) > 1e-8 for a, b in zip(pair, native)):
        raise ValueError('contact evidence timestamps do not match the first native motion segment')
    ego, actor = (np.asarray(positions, dtype=float) for positions in (
        [row['ego']['position_xy_m'] for row in native],
        [row['actor_position_xy_m'] for row in pair],
    ))
    if any(x.shape != (2, 2) or not np.isfinite(x).all() for x in (ego, actor)):
        raise ValueError('contact evidence needs finite 2D positions for both vehicles')
    dt = native[1]['time_s'] - native[0]['time_s']
    ego_v, actor_v = (ego[1] - ego[0]) / dt, (actor[1] - actor[0]) / dt
    return float(np.linalg.norm(ego_v - actor_v))


def score_rollout(episode, result, reference, binding, *, case_id, policy_id, impact_evidence=None):
    """Compute one scored-rollout row from a verified reference and executed states."""
    if result.get('status') != 'completed':
        raise ValueError('score only completed executions; log infrastructure errors separately')
    if binding.get('protocol') != PROTOCOL:
        raise ValueError(f'expected a reference bound to {PROTOCOL}')
    records = episode['records']
    times, progress = _trajectory(records)
    rt, rp = _trajectory(reference['records'])
    horizon = number(episode['config']['duration_s'], 'duration_s')
    if horizon <= 0 or abs(horizon - number(binding['duration_s'], 'reference benchmark horizon')) >= 1e-6:
        raise ValueError('rollout horizon does not match the prescribed benchmark horizon')
    minimum = number(binding['minimum_progress_m'], 'minimum_progress_m')
    if minimum < 0 or abs(rp[-1] - rp[0] - number(binding['witness_progress_m'], 'witness_progress_m')) > .001:
        raise ValueError('reference progress does not match the accepted benchmark witness')
    initial = np.asarray([x['records'][0]['ego']['position_xy_m'] for x in (episode, reference)], dtype=float)
    if (not episode['config'].get('sample_id') or
            episode['config']['sample_id'] != reference['config'].get('sample_id') or
            initial.shape != (2, 2) or not np.isfinite(initial).all() or
            np.linalg.norm(initial[0] - initial[1]) >= 1e-4):
        raise ValueError('rollout and reference do not begin at the same benchmark sample and Ego position')

    contacts = result['contacts']  # Ego-only result, never episode.final_info.collision (can include peer contacts).
    collision = result['collision']
    if not isinstance(contacts, list) or type(collision) is not bool or collision != bool(contacts):
        raise ValueError('result.collision must agree with the recorded Ego contacts')
    contact = min(contacts, key=lambda row: number(row['time_s'], 'contact time'), default=None)
    first_contact = contact['time_s'] if contact is not None else None
    impact = None
    if contact is not None:
        if not times[0] < first_contact <= times[-1] + 1e-8:
            raise ValueError('first contact is outside the native motion samples')
        index = min(int(np.searchsorted(times, first_contact, side='left')), len(times) - 1)
        impact = impact_velocity(records, index, contact, impact_evidence)

    full_end = min(horizon, float(times[-1]))
    end = min(full_end, first_contact) if collision else full_end
    receipts = result.get('policy_receipts') or []
    handoff = result.get('warm_handoff') or {}
    diagnostics = dict(protocol=PROTOCOL, first_ego_contact_s=first_contact,
                       quality_end_s=end, minimum_progress_m=minimum, policy_calls=len(receipts))
    row = dict(schema_version='driveverse.scored-rollout.v1', case_id=case_id, policy_id=policy_id,
               status='completed', success=False, collision=collision, impact_velocity_mps=impact,
               start_s=end, end_s=end, progress_m=None, reference_progress_m=None,
               comfort=None, scoring=diagnostics)
    if not receipts:
        if not collision:
            raise ValueError('a contact-free run without policy receipts cannot be scored')
        reason = 'ego_contact_before_policy_takeover'
        diagnostics.update(comfort_unavailable_reason=reason, efficiency_unavailable_reason=reason,
                           control_start_s=None, controlled_progress_m=None,
                           comfort_segments=0, comfortable_segments=0)
        return row

    start = number(handoff['time_s'] if handoff.get('time_s') is not None else receipts[0]['time_s'],
                   'policy control start')
    if not times[0] - 1e-7 <= start <= end + 1e-7 or start < 0:
        raise ValueError('policy handoff is outside the executed pre-contact interval')
    controlled = float(np.interp(full_end, times, progress) - np.interp(start, times, progress))
    if handoff.get('scored_progress_m') is not None and abs(
            controlled - number(handoff['scored_progress_m'], 'archived scored progress')) >= 1e-5:
        raise ValueError('executed progress does not match the saved handoff evidence')
    route_complete = any(x.get('route_complete') is True for x in (episode.get('final_info') or {}, result))
    reached = bool(times[-1] >= horizon - 1e-6)
    success = not collision and (reached or route_complete) and controlled >= minimum - 1e-8
    good, blocks, reason = comfort(records, start, end, contact=collision)
    diagnostics.update(control_start_s=start, controlled_progress_m=controlled, completed_horizon=reached,
                       route_complete=route_complete, comfortable_segments=int(good), comfort_segments=blocks,
                       comfort_unavailable_reason=reason)
    row.update(start_s=start, end_s=max(start, end), success=success,
               comfort=float(good / blocks) if blocks else None)

    a, b = max(start, float(rt[0])), min(end, float(rt[-1]))
    diagnostics['efficiency_interval_s'] = [a, b] if b > a + 1e-8 else None
    if b <= a + 1e-8:
        diagnostics['efficiency_unavailable_reason'] = 'no_common_reference_policy_interval'
    else:
        ref_delta = float(np.interp(b, rt, rp) - np.interp(a, rt, rp))
        test_delta = float(np.interp(b, times, progress) - np.interp(a, times, progress))
        diagnostics.update(reference_progress_same_interval_m=ref_delta,
                           efficiency_unavailable_reason='nonpositive_reference_progress' if ref_delta <= 1e-6 else None)
        row.update(start_s=a, end_s=b, progress_m=test_delta,
                   reference_progress_m=ref_delta if ref_delta > 1e-6 else None)
    rollout_scores(row)  # A successful run must have both quality metrics.
    return row
