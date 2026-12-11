import base64
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from closed_loop.commands import evaluate
from closed_loop.evaluation.deployment import SCHEMA, load_deployment, require_vlm, validate_opendwm_paths
from closed_loop.evaluation.multiview import WAYMO_VIEWS
from closed_loop.runtime.artifacts import read, write
from closed_loop.runtime.config import ROOT, load_config
from examples.http_policy_agent import HTTPPolicyAgent
from examples.smoke import build_multiview_case


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.profile = self.root / 'profiles/deployment.json'

    def profile_with(self, **fields):
        write(self.profile, dict(schema_version=SCHEMA, **fields))

    def test_check_resolves_custom_factory_without_constructing_it(self):
        manifest = build_multiview_case(self.root/'fixture')
        self.profile_with(policy={'factory': 'examples.http_policy_agent:create_multiview_policy',
                                  'settings': {'url': 'http://127.0.0.1:1'}},
                          world_model='geometry', actor={'mode': 'recorded'})
        output = StringIO()
        with patch('examples.http_policy_agent.create_multiview_policy') as factory, redirect_stdout(output):
            evaluate.main(['--case-manifest', str(manifest), '--deployment', str(self.profile), '--check'])
        factory.assert_not_called()
        checked = json.loads(output.getvalue())
        self.assertEqual(checked['status'], 'checked')
        self.assertEqual(checked['case_id'], 'synthetic_straight')
        self.assertEqual(checked['views'], WAYMO_VIEWS)
        self.assertEqual(checked['actor_mode'], 'recorded')

    def test_invalid_view_order_and_missing_role_key_are_rejected(self):
        self.profile_with(views=['front', 'front'])
        with self.assertRaisesRegex(ValueError, 'unique'):
            load_deployment(self.profile)
        with patch.dict(os.environ, {'DV_TEST_BASE_URL': 'http://127.0.0.1:1234',
                                     'DV_TEST_API_KEY': '', 'DRIVING_API_KEY': 'another-service'}):
            with self.assertRaisesRegex(ValueError, 'DV_TEST_API_KEY'):
                require_vlm({'model': 'local', 'config_prefix': 'DV_TEST'})

    def test_check_reports_missing_case_frame_and_factory(self):
        manifest = build_multiview_case(self.root/'fixture')
        args = ['--case-manifest', str(manifest), '--deployment', str(self.profile), '--check']
        self.profile_with(policy={'factory': 'examples.http_policy_agent:missing_factory'},
                          world_model='geometry', actor={'mode': 'recorded'})
        errors = StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit):
            evaluate.main(args)
        self.assertIn('policy factory examples.http_policy_agent:missing_factory', errors.getvalue())
        (manifest.parent/'initial.png').unlink()
        errors = StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit):
            evaluate.main(args)
        self.assertIn('case has no first-frame image for side_left', errors.getvalue())

    def test_opendwm_preflight_expands_paths_in_worker_environment(self):
        model = self.root/'OpenDWM'
        (model/'repos/OpenDWM/src/dwm').mkdir(parents=True)
        (model/'.venv/bin').mkdir(parents=True)
        (model/'.venv/bin/python').touch()
        base = model/'model'
        base.mkdir()
        scene = self.root/'scene.json'
        write(scene, {'pipeline': {'pretrained_model_name_or_path': '${DRIVEVERSE_OPENDWM_ROOT}/model',
                                   'model_checkpoint_path': '${DRIVEVERSE_OPENDWM_ROOT}/model/checkpoint.pth'}})
        settings = {'model_root': str(model), 'config': str(scene)}
        with self.assertRaisesRegex(ValueError, 'model checkpoint does not exist'):
            validate_opendwm_paths(settings, check_assets=True)
        (base/'checkpoint.pth').touch()
        validate_opendwm_paths(settings, check_assets=True)

    def test_trajectory_profile_checks_factory_and_controls_real_feedback(self):
        from examples.trajectory_planner import StraightLinePlanner

        manifest = build_multiview_case(self.root/'fixture')
        case = read(manifest)
        data_root = self.root/'data'
        (data_root/'cases').mkdir(parents=True)
        manifest.parent.rename(data_root/'cases'/case['id'])
        profile = ROOT/'configs/evaluation_trajectory_cpu.json'
        args = ['--data-root', str(data_root), '--case-id', case['id'], '--deployment', str(profile)]
        with patch('examples.trajectory_planner.create_planner', side_effect=AssertionError('preflight ran the factory')):
            stdout = StringIO()
            with redirect_stdout(stdout):
                evaluate.main([*args, '--check'])
            self.assertEqual(json.loads(stdout.getvalue())['planner_factory'],
                             'examples.trajectory_planner:create_planner')

        planner = StraightLinePlanner({'acceleration_mps2': -.5})
        out = self.root/'trajectory'
        with patch('examples.trajectory_planner.create_planner', return_value=planner), \
             patch.object(planner, 'predict', wraps=planner.predict) as calls:
            with redirect_stdout(StringIO()):
                evaluate.main([*args, '--out', str(out)])
        requests = [call.args[0] for call in calls.call_args_list]
        self.assertGreaterEqual(len(requests), 2)
        first, second = requests[:2]
        self.assertEqual(list(second['views']), WAYMO_VIEWS)
        self.assertLess(second['ego']['speed_mps'], first['ego']['speed_mps'])
        self.assertTrue(second['camera_history'])
        self.assertTrue(second['ego_history'])
        self.assertTrue(all(row['time_s'] < second['time_s'] for row in second['camera_history']))
        result = read(out/'result.json')
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['purpose'], 'integration_smoke')
        self.assertAlmostEqual(result['policy_receipts'][0]['action']['acceleration_mps2'], -.5)

    def test_multiview_http_adapter_uses_only_public_observations(self):
        manifest = build_multiview_case(self.root/'fixture')
        write(self.profile.parent/'wm.json', {
            'factory': 'closed_loop.evaluation.multiview:create_geometry',
        })
        requests = []

        class LocalPolicy(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                requests.append((self.path, payload))
                reply = {}
                if self.path == '/act':
                    observation = payload['observation']
                    reply = {'action': dict(schema_version='driving.action.v1',
                                            observation_id=observation['observation_id'],
                                            valid_for_s=observation['control_period_s'],
                                            acceleration_mps2=0.5, lateral_speed_mps=0.)}
                data = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        out = self.root/'evaluation'
        with ThreadingHTTPServer(('127.0.0.1', 0), LocalPolicy) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                self.profile_with(policy={'adapter': 'http',
                                          'settings': {'url': f'http://127.0.0.1:{server.server_port}', 'timeout_s': 3}},
                                  world_model='wm.json', views=WAYMO_VIEWS,
                                  actor={'mode': 'online', 'model': 'unused', 'config_prefix': 'DV_UNUSED'})
                evaluate.main(['--case-manifest', str(manifest), '--deployment', str(self.profile),
                               '--actor-mode', 'recorded', '--out', str(out)])
            finally:
                server.shutdown()
                thread.join()

        route, reset = requests[0]
        self.assertEqual(route, '/reset')
        self.assertEqual(reset['interface']['camera_order'], WAYMO_VIEWS)
        self.assertNotIn('initial_bundle', reset['interface'])
        observations = []
        for route, payload in requests[1:]:
            self.assertEqual(route, '/act')
            observation = payload['observation']
            observations.append(observation)
            self.assertEqual(list(observation['views']), WAYMO_VIEWS)
            self.assertNotIn('actors', observation)
            self.assertNotIn('actors', observation['ego'])
            for frame in observation['views'].values():
                self.assertNotIn('image_path', frame)
                self.assertEqual(frame['time_s'], observation['time_s'])
                self.assertTrue(base64.b64decode(frame['image_base64']))
        self.assertGreaterEqual(len(observations), 2)
        self.assertGreater(observations[-1]['time_s'], observations[0]['time_s'])
        self.assertGreater(observations[-1]['ego']['speed_mps'], observations[0]['ego']['speed_mps'])
        result = json.loads((out/'result.json').read_text())
        self.assertEqual(result['status'], 'completed')
        self.assertFalse(result['generated'])
        self.assertEqual(result['purpose'], 'integration_smoke')
        self.assertEqual(read(out/'run_request.json')['actor_mode'], 'recorded')

    def test_single_view_policy_consumes_worker_generated_feedback(self):
        from closed_loop.agents.driving_agent import AgentRunner
        from closed_loop.development.development_policy import create_policy
        from closed_loop.simulation.environment import GeneratedDrivingEnv

        config = load_config(ROOT/'configs/closed_loop_smoke.json')
        config['scenario']['duration_s'] = 1.
        config['world_model'].update(
            factory='wm_fake_backend:create_backend', python_path=[str(ROOT/'tests')])
        inputs = []

        def post(client, route, payload):
            if route == '/reset':
                return {}
            observation = payload['observation']
            inputs.append(observation)
            self.assertEqual(set(observation['ego']), {'speed_mps'})
            self.assertEqual(observation['observation_backend']['name'], 'fake-test-model')
            self.assertTrue(observation['observation_backend']['generated'])
            self.assertTrue(base64.b64decode(observation['image_jpeg_base64']))
            return dict(schema_version='driving.action.v1', observation_id=observation['observation_id'],
                        valid_for_s=observation['control_period_s'], acceleration_mps2=0.5, lateral_speed_mps=0.)

        policy = create_policy({'url': 'http://localhost:1'})
        env = GeneratedDrivingEnv(config['scenario'], config['world_model'], self.root/'wm_trial')
        try:
            with patch.object(HTTPPolicyAgent, '_post', post):
                result = AgentRunner(env, policy).run()
        finally:
            env.close()
            policy.close()
        self.assertEqual(result['steps'], 2)
        self.assertGreater(inputs[1]['ego']['speed_mps'], inputs[0]['ego']['speed_mps'])
        self.assertGreater(inputs[1]['time_s'], inputs[0]['time_s'])
