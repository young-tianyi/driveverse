import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

import numpy as np
from closed_loop.actors.harness_actor import HarnessActor
from closed_loop.simulation.world_scenario import WorldScenarioEnv,WSActorAgent
from closed_loop.agents.driving_agent import observation_for_agent
from closed_loop.actors.actor_control import actor_observation
from closed_loop.simulation.interactive_env import InteractiveConfig,create_interactive_env
from closed_loop.simulation.driving_replay import replay_episode

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'output/dataset_review/generation/dab65c94aabd47adb2fc33b04da97e51/episode'


@unittest.skipUnless(SOURCE.exists(),'local WS fixture absent')
class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.cfg=json.loads((SOURCE/'config.json').read_text())['scenario']
        self.cfg.update(background_traffic_version=6,road_height_version=1,duration_s=1.6)
        self.env=WorldScenarioEnv(self.cfg,self.root/'ws_run');self.addCleanup(self.env.close)
        self.env.reset()

    def settings(self):
        return dict(model='gpt-6-astra',log_dir=str(self.root/'calls'),actor_policy='harness')

    def decision(self,obs):
        lo,hi=obs['self']['lateral_offset_limits_m']
        return dict(seq=obs['seq'],target_speed=3.,duration=.5,lateral_offset=float(np.clip(0.,lo,hi)),
            stop_at=None,guard='lead',note='test current observed timing')

    def test_vehicle_policy_selected_pedestrian_keeps_walking_policy(self):
        class FakeWalking:
            def __init__(self,settings):self.chunk={};self.cursor=0
            def reset(self,metadata):pass
            def act(self,obs):return dict(actor_id=obs['actor_control']['actor_id'],acceleration_mps2=0.,lateral_speed_mps=0.)
        actors=WSActorAgent(self.settings());actors.bind_environment(self.env);actors.reset(self.env.interface_metadata())
        with patch('closed_loop.agents.chunk_actor_agent.ChunkActorAgent',FakeWalking),patch.object(HarnessActor,'decide',side_effect=self.decision):
            result=actors.act(actor_observation(self.env,observation_for_agent(self.env.observe())))
        self.assertEqual(len(result['actions']),len(self.env.multi_specs))
        for i,spec in self.env.multi_specs.items():
            agent=actors.agents[spec['actor_id']]
            self.assertEqual(isinstance(agent,HarnessActor),self.env._roster[i]['category']=='automobile')

    def test_replans_after_mission_revision_and_replays_commands(self):
        i=next(i for i in self.env.multi_specs if self.env._roster[i]['category']=='automobile')
        aid=self.env._roster[i]['id'];agent=HarnessActor(self.settings(),self.env,aid)
        agent.reset(self.env.interface_metadata());seen=[]
        def decide(obs):seen.append(copy.deepcopy(obs));return self.decision(obs)
        for k in range(3):
            public=actor_observation(self.env,observation_for_agent(self.env.observe()))
            public['actor_control']=next(c for c in public.pop('actor_controls') if c['actor_id']==aid)
            if k==1:public['actor_control']['target']='new mission now';agent.next_time=None
            with patch.object(agent,'decide',side_effect=decide):action=agent.act(public)
            actions=[action if s['actor_id']==aid else dict(actor_id=s['actor_id'],acceleration_mps2=0.,lateral_speed_mps=0.)
                     for s in self.env.multi_specs.values()]
            self.env.step(dict(acceleration_mps2=0.,lateral_speed_mps=0.),actor_action=dict(
                schema_version='actor.actions.v1',observation_id=self.env.observation_id,
                valid_for_s=self.env.config.dt_s,actions=actions))
        self.assertGreaterEqual(len(seen),2)
        self.assertEqual(seen[1]['mission'],'new mission now')
        self.assertTrue(seen[0]['ego_constant_motion_predictions'])
        episode=self.env.save_episode(self.root/'saved')
        _,check=replay_episode(episode);self.assertTrue(check['verified'])

    def test_harness_uses_runtime_limits_beyond_archive_single_case_offsets(self):
        aid=next(s['actor_id'] for i,s in self.env.multi_specs.items() if self.env._roster[i]['category']=='automobile')
        agent=HarnessActor(self.settings(),self.env,aid);agent.reset(self.env.interface_metadata())
        agent.client=NS(api_format='chat',response_format='omit',reasoning_effort='omit',model='gpt-6-astra',
            max_output_tokens=1000,timeout_s=1.,endpoint='unused',api_key='')
        obs=dict(seq=0,self={'target_speed_limits_mps':[0.,25.],'lateral_offset_limits_m':[5.,8.]})
        action=dict(seq=0,target_speed=22.,duration=.5,lateral_offset=6.,stop_at=None,guard='lead',note='runtime geometry')
        response={'choices':[{'message':{'content':json.dumps(action)}}]}
        with patch('closed_loop.agents.scenario_director._post_json',return_value=response) as transport:
            actual=agent.decide(obs)
        self.assertEqual(actual,action)
        self.assertEqual(transport.call_args[0][1]['model'],'gpt-6-astra')

    def test_actor_keeps_action_horizon_on_quarter_second_grid(self):
        cfg=dict(self.cfg,dt_s=.25,physics_dt_s=1/60,duration_s=.75)
        env=WorldScenarioEnv(cfg,self.root/'quarter_actor');self.addCleanup(env.close);env.reset()
        aid=next(s['actor_id'] for i,s in env.multi_specs.items() if env._roster[i]['category']=='automobile')
        agent=HarnessActor(self.settings(),env,aid);agent.reset(env.interface_metadata());seen=[]
        def decide(obs):
            seen.append(obs['time_s']);return dict(self.decision(obs),duration=.4)
        for _ in range(3):
            public=actor_observation(env,observation_for_agent(env.observe()))
            public['actor_control']=next(c for c in public.pop('actor_controls') if c['actor_id']==aid)
            with patch.object(agent,'decide',side_effect=decide):action=agent.act(public)
            actions=[action if s['actor_id']==aid else dict(actor_id=s['actor_id'],acceleration_mps2=0.,lateral_speed_mps=0.) for s in env.multi_specs.values()]
            env.step(dict(acceleration_mps2=0.,lateral_speed_mps=0.),actor_action=dict(
                schema_version='actor.actions.v1',observation_id=env.observation_id,valid_for_s=.25,actions=actions))
        np.testing.assert_allclose(seen,[0.,.5],atol=1e-8)

    def test_ego_keeps_action_horizon_on_quarter_second_grid(self):
        from closed_loop.harness_runtime.harness_ego import HarnessEgo
        cfg=dict(self.cfg,dt_s=.25,physics_dt_s=1/60,duration_s=.75)
        env=WorldScenarioEnv(cfg,self.root/'quarter_ego');self.addCleanup(env.close);env.reset()
        ego=HarnessEgo(self.settings());ego.bind_environment(env);ego.reset(env.interface_metadata());seen=[]
        def decide(obs):
            seen.append(obs['time_s'])
            return dict(seq=obs['seq'],target_speed=4.,duration=.4,lateral_offset=0.,stop_at=None,guard='lead',note='maintain maneuver')
        for _ in range(3):
            with patch.object(ego,'decide',side_effect=decide):action=ego.act(observation_for_agent(env.observe()))
            actions=[dict(actor_id=s['actor_id'],acceleration_mps2=0.,lateral_speed_mps=0.) for s in env.multi_specs.values()]
            env.step(action,actor_action=dict(schema_version='actor.actions.v1',
                observation_id=env.observation_id,valid_for_s=.25,actions=actions))
        np.testing.assert_allclose(seen,[0.,.5],atol=1e-8)

    def test_restored_ego_preserves_display70_duration_and_context(self):
        from closed_loop.harness_runtime.harness_ego import HarnessEgo
        cfg=dict(self.cfg,dt_s=8/30,physics_dt_s=1/30,duration_s=1.6)
        env=WorldScenarioEnv(cfg,self.root/'legacy_ego');self.addCleanup(env.close);env.reset()
        ego=HarnessEgo(self.settings());ego.bind_environment(env);ego.reset(env.interface_metadata());seen=[]
        def decide(obs):
            seen.append(copy.deepcopy(obs))
            return dict(seq=obs['seq'],target_speed=4.,duration=.7,lateral_offset=0.,stop_at=None,guard='lead',note='original horizon')
        for _ in range(4):
            with patch.object(ego,'decide',side_effect=decide):action=ego.act(observation_for_agent(env.observe()))
            actions=[dict(actor_id=s['actor_id'],acceleration_mps2=0.,lateral_speed_mps=0.) for s in env.multi_specs.values()]
            env.step(action,actor_action=dict(schema_version='actor.actions.v1',
                observation_id=env.observation_id,valid_for_s=8/30,actions=actions))
        np.testing.assert_allclose([o['time_s'] for o in seen],[0.,.8],atol=1e-8)
        self.assertTrue(all('control_period_s' not in o and 'execution_note' not in o for o in seen))
        self.assertTrue(all(d['duration']==.7 for d in ego.decisions))


if __name__=='__main__':unittest.main()
