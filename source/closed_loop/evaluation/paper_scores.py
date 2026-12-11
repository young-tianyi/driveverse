"""Offline Table 1 aggregation of scored rollouts; no simulator or models."""

import math
from statistics import mean


def unique_ids(values, label):
    if (not isinstance(values, list) or not values
            or any(not isinstance(value, str) or not value.strip() for value in values)
            or len(values) != len(set(values))):
        raise ValueError(f'{label} must contain unique, nonempty IDs')
    return values


def number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number')
    return value


def rollout_scores(run):
    # Require the official per-rollout decisions. Runtime completion and
    # development acceptance use different criteria from paper success.
    success, collision = run['success'], run['collision']
    if type(success) is not bool or type(collision) is not bool or (success and collision):
        raise ValueError('success and collision must be booleans and cannot both be true')
    start = number(run['start_s'], 'start_s')
    end = number(run['end_s'], 'end_s')
    if start < 0 or end < start:
        raise ValueError('invalid scoring interval')
    impact = run['impact_velocity_mps']
    if collision:
        if number(impact, 'impact_velocity_mps') < 0:
            raise ValueError('impact_velocity_mps cannot be negative')
    elif impact is not None:
        raise ValueError('impact_velocity_mps must be null for a non-collision rollout')
    comfort = run['comfort']
    if comfort is not None and not 0 <= number(comfort, 'comfort') <= 1:
        raise ValueError('comfort must be a fraction in [0, 1]')
    progress = run['progress_m']
    if progress is not None:
        progress = number(progress, 'progress_m')
    ref = run['reference_progress_m']
    efficiency = None
    if ref is not None:
        if number(ref, 'reference_progress_m') <= 0 or progress is None:
            raise ValueError('E requires measured progress and a positive reference denominator')
        efficiency = min(1., max(0., progress / ref))
    if success and (comfort is None or efficiency is None):
        raise ValueError('successful rollout needs comfort and efficiency to compute OS')
    return dict(success=success, collision=collision, impact=impact, comfort=comfort,
                efficiency=efficiency, overall=.5*(comfort+efficiency) if success else 0.)


def aggregate(index, runs):
    """Use the full declared case × policy matrix and expose metric coverage."""
    if not isinstance(index, dict) or index.get('schema_version') != 'driveverse.score-index.v1':
        raise ValueError('expected driveverse.score-index.v1')
    case_ids = unique_ids(index.get('case_ids'), 'case_ids')
    policy_ids = unique_ids(index.get('policy_ids'), 'policy_ids')
    expected = {(case, policy) for case in case_ids for policy in policy_ids}
    scores = {}
    blocked = {}
    for line, row in enumerate(runs, 1):
        if not isinstance(row, dict) or row.get('schema_version') != 'driveverse.scored-rollout.v1':
            raise ValueError(f'rollout {line}: expected driveverse.scored-rollout.v1')
        key = (row.get('case_id'), row.get('policy_id'))
        if any(not isinstance(value, str) for value in key) or key not in expected:
            raise ValueError(f'rollout {line}: unexpected case/policy pair {key}')
        if key in scores or key in blocked:
            raise ValueError(f'duplicate rollout for {key}')
        if row.get('status') != 'completed':
            blocked[key] = row.get('status')
            continue
        try:
            scores[key] = rollout_scores(row)
        except (KeyError, ValueError) as error:
            raise ValueError(f'{key}: invalid scored rollout: {error}') from error
    missing = expected - scores.keys() - blocked.keys()
    if missing or blocked:
        raise ValueError(f'incomplete result matrix: {len(missing)} missing, {len(blocked)} not completed; '
                         f'first missing pairs: {sorted(missing)[:3]}; '
                         f'first noncompleted pairs: {sorted(blocked.items())[:3]}')

    def available(rows, field, factor=1):
        values = [row[field] for row in rows if row[field] is not None]
        return (factor*mean(values) if values else None), len(values)

    table = []
    for policy in policy_ids:
        rows = [scores[case, policy] for case in case_ids]
        impact, n_impact = available(rows, 'impact')
        comfort, n_comfort = available(rows, 'comfort', 100)
        efficiency, n_efficiency = available(rows, 'efficiency', 100)
        table.append(dict(policy_id=policy, N=len(rows), SR=100*mean(row['success'] for row in rows),
                          CR=100*mean(row['collision'] for row in rows), IV=impact, C=comfort, E=efficiency,
                          OS=100*mean(row['overall'] for row in rows),
                          available=dict(IV=n_impact, C=n_comfort, E=n_efficiency)))
    return dict(schema_version='driveverse.score-table.v1', case_ids=case_ids, policies=table)


def reference_progress(episode, start_s, end_s, *, interpolate=False):
    """Read route progress without replaying dynamics or calling the reference policy."""
    from bisect import bisect_left

    start_s, end_s = number(start_s, 'start_s'), number(end_s, 'end_s')
    if end_s < start_s:
        raise ValueError('end_s precedes start_s')
    if episode.get('schema_version') != 'interactive.episode.v1':
        raise ValueError('expected interactive.episode.v1')
    rows = episode['records']
    samples = [(number(row['time_s'], 'time_s'), number(row['ego']['route_s_m'], 'route_s_m'))
               for row in rows]
    timestamps = [time for time, _ in samples]
    if not timestamps or any(a >= b for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError('reference needs strictly increasing executed timestamps')

    def position(time):
        i = bisect_left(timestamps, time)
        for match in (i, i-1):
            if 0 <= match < len(samples) and abs(timestamps[match]-time) <= 1e-8:
                return samples[match][1]
        if i == 0 or i == len(samples):
            raise ValueError(f'{time}s is outside the recorded reference horizon')
        if not interpolate:
            raise ValueError(f'{time}s is between recorded samples; use --interpolate for a diagnostic estimate')
        t0, s0 = samples[i-1]
        t1, s1 = samples[i]
        return s0 + (s1-s0)*(time-t0)/(t1-t0)

    return position(end_s) - position(start_s)
