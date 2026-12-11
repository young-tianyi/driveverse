"""Adapt a waypoint planner to the public multi-camera action interface."""

from collections import deque
from copy import deepcopy
from math import isfinite
import re

from benchmark_interfaces import resolve_factory


FACTORY = 'closed_loop.evaluation.trajectory_policy:create_policy'
REQUEST_SCHEMA = 'driveverse.trajectory-request.v1'
VIEW_FIELDS = ('image_path', 'time_s', 'intrinsics', 'sensor_to_ego')
EGO_FIELDS = ('route_s_m', 'speed_mps', 'lateral_offset_m', 'position_xy_m',
              'heading_xy', 'steering_angle_rad')
EPS = 1e-7


def finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f'{label} must be a finite number')
    return float(value)


def validate_settings(settings, views=None):
    allowed = {'planner_factory', 'planner_settings', 'camera_order', 'camera_history_frames',
               'ego_history_samples', 'lookahead_s'}
    if set(settings) - allowed:
        raise ValueError(f'unknown trajectory policy settings: {sorted(set(settings) - allowed)}')
    factory = settings.get('planner_factory')
    if not isinstance(factory, str) or not re.fullmatch(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*', factory):
        raise ValueError('policy.settings.planner_factory must be module:function')
    if not isinstance(settings.get('planner_settings', {}), dict):
        raise ValueError('policy.settings.planner_settings must be a JSON object')
    order = settings.get('camera_order')
    if 'camera_order' in settings and (
            not isinstance(order, list) or not order or
            any(not isinstance(name, str) or not re.fullmatch('[a-z0-9_]+', name) for name in order) or
            len(set(order)) != len(order)):
        raise ValueError('policy.settings.camera_order must list unique lowercase camera IDs')
    if order and views is not None and set(order) - set(views):
        raise ValueError(f'planner cameras are not available in evaluation views: {sorted(set(order) - set(views))}')
    for name in ('camera_history_frames', 'ego_history_samples'):
        size = settings.get(name, 0)
        if type(size) is not int or size < 0:
            raise ValueError(f'policy.settings.{name} must be a nonnegative integer')
    if finite_number(settings.get('lookahead_s', 0.75), 'policy.settings.lookahead_s') <= EPS:
        raise ValueError('policy.settings.lookahead_s must be greater than 1e-7 seconds')
    return factory


def normalized_waypoints(plan):
    if not isinstance(plan, dict) or not isinstance(plan.get('waypoints'), list) or not plan['waypoints']:
        raise ValueError('predict() must return an object with a nonempty waypoints list')
    points = [(0., 0., 0.)]
    for i, point in enumerate(plan['waypoints']):
        if not isinstance(point, dict):
            raise ValueError(f'waypoints[{i}] must be an object')
        t, x, y = (finite_number(point.get(key), f'waypoints[{i}].{key}')
                   for key in ('time_s', 'x_m', 'y_m'))
        if t - points[-1][0] <= EPS:
            raise ValueError('waypoint times must be positive and strictly increasing')
        points.append((t, x, y))
    return points


def interpolate_target(points, lookahead_s):
    t = min(lookahead_s, points[-1][0])
    for (start, x0, y0), (end, x1, y1) in zip(points, points[1:]):
        if t <= end:
            weight = (t - start) / (end - start)
            return t, (1. - weight)*x0 + weight*x1, (1. - weight)*y0 + weight*y1
    raise AssertionError('waypoints do not cover the selected lookahead')


def selected_fields(value, names):
    return {name: deepcopy(value[name]) for name in names if name in value}


def record_sample(samples, time_s, payload):
    if samples and time_s < samples[-1]['time_s'] - EPS:
        raise ValueError('planner history must arrive in chronological order')
    sample = {'time_s': time_s, **payload}
    if samples and abs(time_s - samples[-1]['time_s']) <= EPS:
        samples[-1] = sample
    else:
        samples.append(sample)


class TrajectoryPolicy:
    def __init__(self, planner, settings):
        self.planner = planner
        self.settings = settings
        self.diagnostic = bool(getattr(planner, 'diagnostic', False))
        # Reserve room for the current sample; request history excludes it.
        self.camera_history = deque(maxlen=settings.get('camera_history_frames', 0) + 1)
        self.ego_history = deque(maxlen=settings.get('ego_history_samples', 0) + 1)

    def reset(self, metadata):
        validate_settings(self.settings, metadata['camera_order'])
        self.order = list(self.settings.get('camera_order', metadata['camera_order']))
        self.limits = deepcopy(metadata['limits'])
        self.camera_history.clear()
        self.ego_history.clear()
        reset = getattr(self.planner, 'reset', None)
        if callable(reset):
            public = selected_fields(metadata, ('schema_version', 'episode_id', 'case_id', 'control_period_s',
                                                  'camera_period_s', 'physics_period_s', 'observation_contract',
                                                  'generated', 'output_dir', 'limits'))
            reset(dict(public, camera_order=self.order.copy()))

    def camera_views(self, views):
        result = {}
        for name in self.order:
            if name not in views:
                raise ValueError(f'planner requires camera {name!r}')
            view = views[name]
            result[name] = {field: deepcopy(view[field]) for field in VIEW_FIELDS}
            if 'image_capture_time_s' in view:
                result[name]['image_capture_time_s'] = view['image_capture_time_s']
        return result

    def observe_camera(self, time_s, views):
        if self.camera_history.maxlen > 1:
            record_sample(self.camera_history, time_s, {'views': self.camera_views(views)})

    def observe_executed_ego(self, time_s, ego):
        if self.ego_history.maxlen > 1:
            record_sample(self.ego_history, time_s, {'ego': selected_fields(ego, EGO_FIELDS)})

    def act(self, observation):
        observation.require_views(self.order)
        now = observation.time_s
        views = self.camera_views(observation.views)
        ego = selected_fields(observation.ego, EGO_FIELDS)
        speed = finite_number(ego.get('speed_mps'), 'ego.speed_mps')
        self.observe_camera(now, views)
        self.observe_executed_ego(now, ego)
        request = dict(schema_version=REQUEST_SCHEMA, observation_id=observation.observation_id,
                       time_s=now, control_period_s=observation.control_period_s,
                       camera_order=self.order.copy(), views=views, ego=ego,
                       navigation=deepcopy(observation.navigation),
                       camera_history=deepcopy(list(self.camera_history)[:-1]),
                       ego_history=deepcopy(list(self.ego_history)[:-1]))
        points = normalized_waypoints(self.planner.predict(request))
        t, x, y = interpolate_target(points, self.settings.get('lookahead_s', 0.75))
        acceleration = 2. * (max(0., x) / t - speed) / t
        lateral_speed = y / t
        return dict(schema_version='driving.action.v1',
                    observation_id=observation.observation_id,
                    valid_for_s=observation.control_period_s,
                    acceleration_mps2=self.clamp('acceleration_mps2', acceleration),
                    lateral_speed_mps=self.clamp('lateral_speed_mps', lateral_speed))

    def clamp(self, key, value):
        low, high = self.limits[key]
        return min(high, max(low, value))

    def close(self):
        close = getattr(self.planner, 'close', None)
        if callable(close):
            close()


def create_policy(settings):
    factory = resolve_factory(validate_settings(settings))
    planner = factory(deepcopy(settings.get('planner_settings', {})))
    policy = TrajectoryPolicy(planner, settings)
    if not callable(getattr(planner, 'predict', None)):
        policy.close()
        raise ValueError('trajectory planner must implement predict(request)')
    return policy
