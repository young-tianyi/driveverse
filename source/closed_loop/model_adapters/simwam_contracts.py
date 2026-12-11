"""Actor-free single-camera policy boundary and replaceable WM factory names.

These contracts wrap the existing, validated driving.action.v1 and
world_model.request.v1 runtime. They do not implement a new simulator.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from typing import Any, Protocol


class DrivingPolicy(Protocol):
    def reset(self, metadata: Mapping[str, Any]) -> None: ...
    def act(self, observation: Mapping[str, Any]) -> Mapping[str, Any]: ...


OBSERVATION_FIELDS = (
    'schema_version', 'observation_id', 'episode_id', 'time_s',
    'control_period_s', 'route_remaining_m', 'image_view', 'coordinate_frames',
    'navigation', 'camera', 'image_jpeg_base64', 'image_path', 'image',
    'observation_backend',
)
EGO_FIELDS = (
    'position_xy_m', 'heading_xy', 'route_s_m', 'lateral_offset_m', 'speed_mps',
)
INTERFACE_FIELDS = (
    'schema_version', 'episode_id', 'observation_schema', 'action_schema',
    'control_period_s', 'physics_period_s', 'clock', 'action_semantics',
    'limits', 'route_tracking', 'coordinate_frames', 'cameras',
)
CONTEXT_FIELDS = frozenset(('run_dir', 'route_xy_m', 'route_s_m', 'limits'))
CONTROLLER_LIMITS = frozenset((
    'max_speed_mps', 'max_acceleration_mps2', 'max_braking_mps2',
    'max_lateral_speed_mps',
))


def policy_observation(observation: Mapping[str, Any]) -> dict[str, Any]:
    """Positive whitelist: current image/own state/task information only.

The raw runtime's observation_for_agent can include actor_control. It must
not be sent directly to ordinary policy plugins. No actor roster, future
plan, reference video or environment object passes this boundary.
    """
    if not isinstance(observation, Mapping):
        raise TypeError('policy observation must be a mapping')
    public = {key: copy.deepcopy(observation[key]) for key in OBSERVATION_FIELDS if key in observation}
    ego = observation.get('ego', {})
    if not isinstance(ego, Mapping):
        raise TypeError('observation.ego must be a mapping')
    public['ego'] = {key: copy.deepcopy(ego[key]) for key in EGO_FIELDS if key in ego}
    identifier = public.get('observation_id')
    if not isinstance(identifier, str) or not identifier:
        raise ValueError('a current observation_id is required')
    timestamp = public.get('time_s')
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
        raise ValueError('observation.time_s must be finite')
    if public.get('image_view', 'front_wide') != 'front_wide':
        raise ValueError('single-view policy boundary requires front_wide')
    return public


def policy_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Expose the static interface without a raw environment or Actor data."""
    public = {key: copy.deepcopy(metadata[key]) for key in INTERFACE_FIELDS if key in metadata}
    if 'cameras' in public:
        public['cameras'] = {'front_wide': copy.deepcopy(public['cameras']['front_wide'])}
    # This optional history is strictly OWN already-executed motion.
    if 'executed_motion_history' in metadata:
        public['executed_motion_history'] = [
            {'time_s': row['time_s'], 'ego': {key: copy.deepcopy(row['ego'][key]) for key in EGO_FIELDS if key in row['ego']}}
            for row in metadata['executed_motion_history']
        ]
    return public


def validate_policy_context(context: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(context, Mapping):
        raise TypeError('policy context must be a mapping')
    extra = set(context) - CONTEXT_FIELDS
    if extra:
        raise ValueError(f'unsupported policy context fields: {sorted(extra)}')
    if not context.get('run_dir'):
        raise ValueError('policy context.run_dir is required')
    limits = context.get('limits', {})
    if not isinstance(limits, Mapping) or set(limits) - CONTROLLER_LIMITS:
        raise ValueError('context.limits must contain only declared controller limits')
    return copy.deepcopy(dict(context))
