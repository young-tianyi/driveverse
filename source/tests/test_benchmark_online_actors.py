"""Online Actor decisions must follow the tested Ego, never the saved controls."""
import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from closed_loop.evaluation.benchmark_actors import OnlineBenchmarkActors
from closed_loop.simulation.driving_replay import replay_environment, replay_episode
from closed_loop.simulation.interactive_env import InteractiveConfig, create_interactive_env
from closed_loop.runtime.artifacts import read
from closed_loop.simulation.rollout_inputs import evaluation_scenario

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('DRIVEVERSE_BENCHMARK_ROOT', ROOT/'output/dataset_review/benchmark'))
CASE = DATA/'cases/25ee8d754987b087a51022b2/case.json'


class ReactiveAgent:
    def __init__(self, settings):
        self.settings = settings
        self.agents = {}; self.peer_messages = []; self.observed = []

    def bind_environment(self, env):self.env = env
    def reset(self, metadata):self.metadata = metadata
    def act(self, observation):
        self.observed.append(copy.deepcopy(observation))
        return dict(schema_version='actor.actions.v1', observation_id=observation['observation_id'],
            valid_for_s=observation['control_period_s'], actions=[dict(actor_id=c['actor_id'],
                acceleration_mps2=-1. if observation['ego']['speed_mps']>5. else 0.,
                lateral_speed_mps=0.) for c in observation['actor_controls']])


@unittest.skipUnless(CASE.exists(), 'local formal case absent')
class OnlineActorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.source = (CASE.parent/read(CASE)['source_episode']).resolve();self.saved = read(self.source)
        original = replay_environment(self.saved, episode_path=self.source)
        scenario, _ = evaluation_scenario(original, self.saved)
        path = scenario.pop('path', None)
        scenario.update(dt_s=1/60, physics_dt_s=1/60, observation_view=None, observation_views=())
        self.core = create_interactive_env(InteractiveConfig(**scenario), scenario_path=path)
        self.core.reset()
        self.mock = patch('closed_loop.evaluation.benchmark_actors.WSActorAgent', ReactiveAgent)
        self.mock.start();self.addCleanup(self.mock.stop)

    def controller(self, saved=None, **settings):
        actors = OnlineBenchmarkActors(saved or self.saved, self.core, self.source,
            Path(self.tmp.name), settings)
        actors.reset(self.core.interface_metadata());self.addCleanup(actors.close)
        return actors

    def test_uses_actual_ego_and_holds_between_independent_actor_ticks(self):
        actors = self.controller()
        self.assertEqual(actors.period, .25)
        first = actors.act(self.core.observe())
        self.assertEqual(first['actions'][0]['acceleration_mps2'], -1.)
        self.assertEqual(actors.agent.metadata['control_period_s'], .25)
        self.core.time_s = .1
        held = actors.act(self.core.observe())
        self.assertEqual(len(actors.agent.observed), 1)
        self.assertEqual(held['actions'], first['actions'])
        self.assertEqual(held['observation_id'], self.core.observation_id)
        self.assertEqual(held['valid_for_s'], 1/60)
        self.core.time_s = .25;self.core.ego_speed = 2.
        second = actors.act(self.core.observe())
        self.assertEqual(len(actors.agent.observed), 2)
        self.assertEqual(second['actions'][0]['acceleration_mps2'], 0.)
        obs = actors.agent.observed[-1]
        self.assertEqual(obs['ego']['speed_mps'], 2.)
        self.assertEqual(obs['control_period_s'], .25)
        self.assertTrue(obs['image_jpeg_base64'])
        self.assertTrue(obs['world_scenario']['participants'])

    def test_case_mission_update_reaches_fresh_actor_without_saved_actions(self):
        saved = copy.deepcopy(self.saved)
        aid = next(iter(self.core.multi_specs.values()))['actor_id']
        saved['records'] = [dict(time_s=0.), dict(time_s=.25, actor_action=dict(
            actions=[dict(actor_id=aid, acceleration_mps2=999.)],
            director_update=dict(update_id='case-task', time_s=0., changes=[dict(
                actor_id=aid, instruction='Updated fixed case mission', role='pressure')])))]
        actors = self.controller(saved)
        action = actors.act(self.core.observe())
        target = next(c['target'] for c in actors.agent.observed[0]['actor_controls'] if c['actor_id']==aid)
        self.assertEqual(target, 'Updated fixed case mission')
        self.assertEqual(action['actions'][0]['acceleration_mps2'], -1.)
        self.assertEqual(action['director_update']['update_id'], 'case-task')
        self.assertEqual(actors.update_index, 1)

    def test_native_assignment_is_retained(self):
        from closed_loop.compatibility.native_control import initial_state
        i = next(iter(self.core.multi_specs));spec = self.core.multi_specs[i]
        spec['native_policy'] = dict(actor_id=spec['actor_id'], family='cut_in', skill='cutin')
        self.core.multi_states[i]['native'] = initial_state(self.core._roster[i])
        actors = self.controller()
        self.assertEqual(actors.agent.settings['actor_policy'], 'native_adv_mix')
        self.assertEqual(actors.agent.settings['native_adv_assignment']['actor_id'], spec['actor_id'])

    def test_ego_braking_debuff_does_not_reduce_actor_braking_limits(self):
        from dataclasses import replace
        self.core.config = replace(self.core.config,max_brake_mps2=3.)
        actors = self.controller()
        self.assertEqual(actors.agent.metadata['limits']['acceleration_mps2'][0],
                         -self.saved['config']['max_brake_mps2'])

    def test_fresh_actions_and_mission_updates_save_a_replayable_run(self):
        actors = self.controller()
        # Cross the original 1.5s mission revision without using any saved controls.
        for _ in range(96):
            action = actors.act(self.core.observe())
            self.core.step(dict(schema_version='driving.action.v1',observation_id=self.core.observation_id,
                valid_for_s=self.core.config.dt_s,acceleration_mps2=0.,lateral_speed_mps=0.), actor_action=action)
        self.assertEqual(actors.update_index,1)
        path = self.core.save_episode(Path(self.tmp.name)/'executed')
        _, verified = replay_episode(path)
        self.assertTrue(verified['verified'])
        updates = [r for r in read(path)['records'] if (r.get('actor_action') or {}).get('director_update')]
        self.assertEqual(len(updates),1)


if __name__=='__main__':unittest.main()
