from unittest import TestCase

from benchmark_interfaces import MultiViewObservation
from closed_loop.evaluation.trajectory_policy import TrajectoryPolicy, validate_settings


class Planner:
    def __init__(self):
        self.requests = []
        self.plan = {'waypoints': [{'time_s': .5, 'x_m': 1.5, 'y_m': .35},
                                   {'time_s': 1., 'x_m': 2., 'y_m': .7}]}

    def reset(self, metadata):
        self.metadata = metadata

    def predict(self, request):
        self.requests.append(request)
        return self.plan


class TrajectoryTests(TestCase):
    def setUp(self):
        self.settings = dict(planner_factory='examples.trajectory_planner:create_planner',
                             camera_order=['front_right', 'front'],
                             camera_history_frames=2, ego_history_samples=2, lookahead_s=.5)
        self.planner = Planner()
        self.policy = TrajectoryPolicy(self.planner, self.settings)
        self.metadata = dict(camera_order=['front', 'front_right'],
                             limits={'acceleration_mps2': [-3., 2.],
                                     'lateral_speed_mps': [-1., 1.]},
                             initial_bundle={'actors': 'private'})
        self.policy.reset(self.metadata)

    @staticmethod
    def views(t, impaired=False):
        return {name: dict(image_path=f'{name}-{t}.jpg', time_s=t,
                           intrinsics=[[1]], sensor_to_ego=[[1]], renderer_state='private',
                           **({'image_capture_time_s': .1} if impaired else {}))
                for name in ('front', 'front_right')}

    def obs(self, t):
        return MultiViewObservation(t, self.views(t, impaired=True), dict(speed_mps=4., actors='private'),
                                    {}, 'current', .25)

    def test_history_is_bounded_causal_and_camera_order_is_explicit(self):
        for t in (0., .1, .2, .3, .4):
            self.policy.observe_camera(t, self.views(t))
            self.policy.observe_executed_ego(t, {'speed_mps': t, 'actor_truth': 'private'})
        action = self.policy.act(self.obs(.4))
        request = self.planner.requests[-1]
        self.assertEqual(list(request['views']), ['front_right', 'front'])
        self.assertEqual(request['camera_order'], list(request['views']))
        self.assertNotIn('initial_bundle', self.planner.metadata)
        self.assertNotIn('actors', request['ego'])
        self.assertNotIn('renderer_state', request['views']['front'])
        self.assertEqual(request['views']['front']['image_capture_time_s'], .1)
        self.assertEqual([row['time_s'] for row in request['camera_history']], [.2, .3])
        self.assertEqual(request['ego_history'][0], {'time_s': .2, 'ego': {'speed_mps': .2}})
        self.assertEqual(action['observation_id'], 'current')
        self.assertEqual(action['valid_for_s'], .25)
        self.assertEqual(action['acceleration_mps2'], -3.)
        self.assertAlmostEqual(action['lateral_speed_mps'], .7)

        self.policy.reset(self.metadata)
        self.policy.act(self.obs(0.))
        self.assertFalse(self.planner.requests[-1]['camera_history'])
        self.assertFalse(self.planner.requests[-1]['ego_history'])

    def test_malformed_and_nonfinite_predictions_fail_explicitly(self):
        for waypoints in ([], [{'time_s': .5, 'x_m': float('nan'), 'y_m': 0.}],
                          [{'time_s': 0., 'x_m': 1., 'y_m': 0.}]):
            with self.subTest(waypoints=waypoints), self.assertRaises(ValueError):
                self.planner.plan = {'waypoints': waypoints}
                self.policy.act(self.obs(0.))

    def test_requires_planner_cameras_at_preflight(self):
        with self.assertRaisesRegex(ValueError, 'not available'):
            validate_settings(self.settings, ['front'])
