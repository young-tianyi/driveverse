"""One duration contract for Director, NPC replay, simulation and media export."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np


TIMING_INSTRUCTIONS = '''
Choose duration_s using duration_policy: the source duration is a MINIMUM, not a
fixed cutoff. Extend only as needed, up to max_duration_s (about 10 seconds).
Finish the last discrete maneuver / peak front-rear conflict, then allow about
1 second to observe its outcome. Ongoing following may stabilize rather than
end. Do not start a new event at the cutoff or simply label an unfinished event
"complete". Keep the sequence compact. Return completion:{
expected_last_event_end_s,observation_tail_s,reason}. Tail must be at least
minimum_observation_tail_s and fit within duration_s. Explain what is complete.
All added-actor and original_actor_edits nominal_controls cover [0,duration_s].
Original commands are preserved over the source prefix unless explicitly edited;
after that prefix originals default to zero acceleration and zero lateral speed
(coast at terminal speed / hold lane; stopped actors stay stopped). If an original
event still needs controls to finish, return original_actor_continuations:[] or
[{actor_id,instruction,nominal_controls:[same fields, covering exactly
[source_duration_s,duration_s]]}]. Do not also put that actor in original_actor_edits.
Ensure every path is long enough for the full duration. Navigation has a finite
length; do not rely on ego driving past its end. Never script or slow Ego for this.
'''


def duration_context(source_duration_s, dt_s, env):
    """Expose real limits and geometry to the Director, without inventing road."""
    maximum = math.ceil(10. / dt_s - 1e-7) * dt_s
    remaining = float(env.route_s[-1] - env.ego_s)
    return {
        'source_duration_s': float(source_duration_s),
        'minimum_duration_s': float(source_duration_s),
        'max_duration_s': max(float(source_duration_s), maximum),
        'control_period_s': float(dt_s),
        'minimum_observation_tail_s': .8,
        'recommended_observation_tail_s': 1.,
        'navigation_remaining_m': remaining,
        'coasting_time_to_navigation_end_s': remaining / env.ego_speed if env.ego_speed > .05 else None,
        'original_continuation_default': 'zero acceleration / zero lateral speed, not source ground truth',
    }


def compile_timing(plan, context, dt_s):
    """Keep the authored plan; quantize its endpoint upward to complete WM blocks."""
    source = float(context['duration_s'])
    policy = context.get('duration_policy', {})
    requested = plan.get('duration_s', source if not policy else None)
    maximum = policy.get('max_duration_s', math.ceil(10. / dt_s - 1e-7) * dt_s)
    if (isinstance(requested, bool) or not isinstance(requested, (int, float)) or
            not math.isfinite(requested) or not source - 2e-6 <= requested <= maximum + 2e-6):
        raise ValueError(f'Director duration_s must be within [{source:.6f}, {maximum:.6f}]')
    completion = plan.get('completion')
    if policy or completion is not None:
        if not isinstance(completion, dict):
            raise ValueError('Director must explain event completion and observation tail')
        end = completion.get('expected_last_event_end_s')
        tail = completion.get('observation_tail_s')
        for value in (end, tail):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError('completion times must be finite numbers')
        if (end < 0 or tail < policy.get('minimum_observation_tail_s', .8) - 2e-6 or
                # Natural-language timing is commonly rounded to hundredths;
                # a few milliseconds must not reject an otherwise complete plan.
                end + tail > requested + .01 or not completion.get('reason')):
            raise ValueError('last event needs an observation tail inside duration_s; extend or retime it')
    for event in plan.get('timeline', []):
        start, end = event['start_s'], event['end_s']
        if (not all(isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t)
                    for t in (start, end)) or not 0 <= start < end <= requested + 2e-6):
            raise ValueError('timeline lies outside Director duration_s')
    steps = math.ceil(requested / dt_s - 1e-7)
    duration = steps * dt_s
    effective = copy.deepcopy(plan)
    effective['duration_s'] = duration
    for name in ('added_actors', 'original_actor_edits', 'original_actor_continuations'):
        for actor in effective.get(name, []):
            segments = actor['nominal_controls']
            if not segments or not math.isclose(segments[-1]['end_s'], requested, abs_tol=2e-6):
                raise ValueError(f'{name} controls must end at Director duration_s')
            segments[-1]['end_s'] = duration
    timing = {'source_duration_s': source, 'director_requested_duration_s': requested,
              'effective_duration_s': duration, 'max_steps': steps, 'control_period_s': dt_s,
              'completion': copy.deepcopy(completion),
              'endpoint_quantization': 'round upward to complete a world-model/control block'}
    return effective, timing


def require_complete_duration(actual_s, expected_s, *, stage):
    if not math.isclose(actual_s, expected_s, abs_tol=2e-6):
        raise ValueError(f'{stage} ended at {actual_s:.3f}s before planned {expected_s:.3f}s; '
                         'check navigation length / termination and retime the design')


def require_complete_video_timeline(timeline, expected_s):
    """The front video must contain every 30 Hz state through the final block."""
    if not timeline or abs(timeline[0]['time_s']) > 2e-6:
        raise ValueError('front video is missing its initial frame')
    require_complete_duration(timeline[-1]['time_s'], expected_s, stage='front video')
    if len(timeline) != round(expected_s * 30) + 1 or any(
            not math.isclose(b['time_s'] - a['time_s'], 1/30, abs_tol=2e-6)
            for a, b in zip(timeline, timeline[1:])):
        raise ValueError('front video has missing frames / incorrect duration')


def audit_exported_media(folder, expected_s):
    """Verify encoded FRONT and WS durations as well as WS timestamp coverage."""
    import cv2
    folder = Path(folder)
    timeline = json.loads((folder/'scenario_evolution.timeline.json').read_text())['frames']
    require_complete_video_timeline(timeline, expected_s)
    report = {}
    for name in ('front.mp4', 'scenario_evolution.mp4'):
        video = cv2.VideoCapture(str(folder/name))
        try:
            count = round(video.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = video.get(cv2.CAP_PROP_FPS)
            if not video.isOpened() or not math.isclose(fps, 30., abs_tol=.001) or count != len(timeline):
                raise ValueError(f'{name} does not cover the complete episode at 30 Hz')
            report[name] = {'frames': count, 'fps': fps, 'encoded_duration_s': count/fps,
                            'simulation_end_s': timeline[-1]['time_s']}
        finally:
            video.release()
    return report


def audit_preserved_trajectories(samples, source, effective, originals, edited):
    """Source truth covers only its prefix; verify the explicit continuation separately."""
    source_times = {round(s['time_s'], 7): s for s in source}
    effective_times = {round(s['time_s'], 7): s for s in effective}
    source_end = max(source_times)
    prefix = {aid: 0. for aid in originals - edited}
    full = {aid: 0. for aid in originals}
    counts = {'source_prefix_samples': 0, 'continuation_samples': 0}

    def compare(sample, old, maximum):
        actual = {a['actor_id']: a for a in sample['actors']}
        expected = {a['actor_id']: a for a in old['actors']}
        for aid in maximum:
            maximum[aid] = max(maximum[aid], float(np.linalg.norm(
                np.asarray(actual[aid]['xy_initial_ego_m']) - expected[aid]['xy_initial_ego_m'])))

    for sample in samples:
        t = round(sample['time_s'], 7)
        if t not in effective_times:
            raise ValueError(f'effective original future missing t={t}')
        compare(sample, effective_times[t], full)
        if t <= source_end:
            if t not in source_times:
                raise ValueError(f'source prefix missing t={t}')
            compare(sample, source_times[t], prefix)
            counts['source_prefix_samples'] += 1
        else:
            counts['continuation_samples'] += 1
    if any(v > 1e-6 for v in prefix.values()) or any(v > 1e-6 for v in full.values()):
        raise ValueError(f'original trajectory audit failed: source_prefix={prefix}, effective={full}')
    return {'original_actor_max_position_deviation_from_source_m': prefix,
            'original_actor_source_comparison_horizon_s': source_end,
            'original_actor_max_position_deviation_from_effective_future_m': full,
            'original_actor_continuation_audit': {**counts,
                'note': 'Continuation is explicit simulation, not additional source ground truth.'}}
