"""WS causal observations, all-event control and frozen state replay."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from closed_loop.simulation.world_scenario import (WorldScenarioEnv, WSActorAgent, frozen_actions,
    FrozenEgo, FrozenActors, run_ws, render_frozen_ws)
from closed_loop.agents.driving_agent import AgentRunner, ConstantAgent, observation_for_agent
from closed_loop.runtime.config import replace_config_dir
from closed_loop.agents.composed_actor_agent import ReferenceCompositionAgent
from closed_loop.simulation.driving_replay import replay_episode

ROOT=Path(__file__).resolve().parents[1]
CASE=Path(os.environ['DRIVEVERSE_TEST_WS_CASE']) if os.environ.get('DRIVEVERSE_TEST_WS_CASE') else None


class FrozenScheduleTests(unittest.TestCase):
    def test_terminal_roundoff_reuses_last_action_without_repeating_takeover(self):
        entry=dict(start_s=0.,end_s=8/30,
            ego_action=dict(acceleration_mps2=-1.),
            actor_action=dict(actions=[],director_update=dict(changes=[])))
        observation=dict(time_s=8/30+1e-12,observation_id='terminal')
        self.assertEqual(FrozenEgo([entry]).act(observation)['acceleration_mps2'],-1.)
        self.assertNotIn('director_update',FrozenActors([entry]).act(observation))
        self.assertIn('director_update',entry['actor_action'])
        self.assertIsNone(FrozenActors([{**entry,'actor_action':None}]).act(observation))
        with self.assertRaisesRegex(ValueError,'does not cover'):
            FrozenEgo([entry]).act({**observation,'time_s':1.})
        with self.assertRaisesRegex(ValueError,'empty'):
            FrozenEgo([]).act(observation)

    def test_actor_messages_share_applied_controls_and_respect_perception_delay(self):
        from types import SimpleNamespace
        controls=[{'actor_id':aid,'target':'contest'} for aid in ('a','b')]
        observation={'time_s':0.,'observation_id':'o','control_period_s':.25,
            'ego':{'speed_mps':5.},'coordinate_frames':{},'navigation':{},'actor_controls':controls}
        with tempfile.TemporaryDirectory() as tmp:
            agent=WSActorAgent({'log_dir':tmp,'experiment_brief':{'coordination':'a goes first; b holds lane',
                'actor_instructions':[{'actor_id':'a','instruction':'enter'}, {'actor_id':'b','instruction':'hold'}]}})
            agent.reset({});seen=[]
            class FakeChunk:
                chunk={'reason':'hold lateral position','controls':[]};cursor=0
                def __init__(self,settings):pass
                def reset(self,metadata):pass
                def act(self,o):
                    seen.append(copy.deepcopy(o))
                    return {'actor_id':o['actor_control']['actor_id'],'acceleration_mps2':0.,'lateral_speed_mps':0.}
            with patch('closed_loop.agents.chunk_actor_agent.ChunkActorAgent',FakeChunk):
                agent.act(observation)
                peer=seen[1]['actor_coordination']
                self.assertEqual(peer['peer_missions'][0]['actor_id'],'a')
                self.assertEqual(peer['peer_messages'][0]['applied_control']['actor_id'],'a')
                self.assertEqual(peer['peer_messages'][0]['intention'],'hold lateral position')
                self.assertNotIn('actor_coordination',observation)
                agent.settings['rear_delays_s']={'b':.5}
                agent.bind_environment(SimpleNamespace(history=[{'time_s':0.,'observation':copy.deepcopy(observation)}]))
                observation['time_s']=1.
                agent.act(observation)
                delayed=seen[-1]['actor_coordination']
                self.assertEqual(delayed['as_of_time_s'],0.)
                self.assertTrue(all(m['time_s']==0. for m in delayed['peer_messages']))

    def test_rear_follower_cannot_accelerate_to_close_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings={'log_dir':tmp,'rear_followers':{'rear':{'initial_speed_mps':5.,'initial_bumper_gap_m':7.4}}}
            agent=WSActorAgent(settings);agent.reset({})
            observation={'time_s':0.,'observation_id':'o','control_period_s':.25,
                'ego':{'speed_mps':5.},'world_scenario':{'participants':[{'actor_id':'rear',
                'position_ego_forward_left_m':[-12.,0.],'dimensions_lw_m':[4.6,1.9]}]},
                'actor_controls':[{'actor_id':'rear','target':'follow','limits':{
                    'acceleration_mps2':[-6.,3.],'lateral_speed_mps':[-1.2,1.2]}}]}
            seen=[];modes=[]
            class FakeChunk:
                def __init__(self,settings):modes.append(settings.get('ws_role'))
                def reset(self,metadata):pass
                def act(self,o):
                    seen.append(copy.deepcopy(o))
                    return {'actor_id':'rear','acceleration_mps2':3.,'lateral_speed_mps':1.}
            with patch('closed_loop.agents.chunk_actor_agent.ChunkActorAgent',FakeChunk):
                first=agent.act(observation)['actions'][0]
                self.assertEqual(first['acceleration_mps2'],0.)
                self.assertEqual(first['lateral_speed_mps'],0.)
                observation['time_s']=1.;observation['ego']['speed_mps']=6.
                observation['world_scenario']['participants'][0]['position_ego_forward_left_m'][0]=-14.
                second=agent.act(observation)['actions'][0]
                self.assertEqual(second['acceleration_mps2'],1.)
                observation['time_s']=2.;observation['ego']['speed_mps']=3.
                third=agent.act(observation)['actions'][0]
                self.assertEqual(third['acceleration_mps2'],0.)
            self.assertEqual(modes,['rear_following'])
            self.assertEqual(seen[0]['actor_control']['limits']['acceleration_mps2'][1],0.)

    def test_controls_come_from_end_record_and_rebind_only_the_observation_id(self):
        records=[{'time_s':0.}, {'time_s':.25,'action':{'requested':{'observation_id':'old','acceleration_mps2':-3.}},
            'actor_action':{'observation_id':'old','actions':[{'actor_id':'a','acceleration_mps2':1.}]}},
            {'time_s':.5,'action':{'requested':{'observation_id':'other','acceleration_mps2':2.}},
             'actor_action':{'observation_id':'other','actions':[]}}]
        entries=frozen_actions({'records':records})
        obs={'time_s':0.,'observation_id':'new'}
        self.assertEqual(FrozenEgo(entries).act(obs)['acceleration_mps2'],-3.)
        self.assertEqual(FrozenActors(entries).act(obs)['observation_id'],'new')
        self.assertEqual(entries[0]['ego_action']['observation_id'],'old')
        self.assertEqual(FrozenEgo(entries).act({**obs,'time_s':.25})['acceleration_mps2'],2.)


@unittest.skipUnless(CASE is not None and (CASE/'config.json').is_file(),'set DRIVEVERSE_TEST_WS_CASE to a prepared WS fixture with config.json')
class WSIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.cfg=replace_config_dir(json.loads((CASE/'config.json').read_text()),CASE)
        self.cfg['scenario'].update(duration_s=16/30,benchmark_continue_after_collision=True)
        self.cfg['output'].update(max_steps=2,video=False)

    def test_observation_is_current_ws_with_only_past_images_and_no_actor_missions(self):
        env=WorldScenarioEnv(self.cfg['scenario'],self.root/'observations_run')
        self.addCleanup(env.close)
        obs,_=env.reset(); public=observation_for_agent(obs)
        self.assertIn('world_scenario',public)
        self.assertEqual(public['image_view'],'world_scenario')
        self.assertTrue(public['image_jpeg_base64'])
        self.assertNotIn('director',json.dumps(public))
        for a in public['world_scenario']['participants']:
            self.assertNotIn('instruction',a)
        self.assertLessEqual(max(public['world_scenario']['history_times_s']),public['time_s'])
        np.testing.assert_array_equal(env.observe()['image'],obs['image'])

    def test_front_ego_and_privileged_actor_receive_distinct_actual_images(self):
        self.cfg['scenario'].update(duration_s=2/30,dt_s=1/30)
        env=WorldScenarioEnv(self.cfg['scenario'],self.root/'front_run',ego_view='front_geometry')
        self.addCleanup(env.close)
        ego_seen=[];actor_seen=[];metadata=[]
        class Ego(ConstantAgent):
            def reset(self,meta):metadata.append(meta)
            def act(self,obs):
                ego_seen.append(copy.deepcopy(obs))
                return super().act(obs)
        class Actor(ReferenceCompositionAgent):
            def act(self,obs):
                actor_seen.append(copy.deepcopy(obs))
                return super().act(obs)
        AgentRunner(env,Ego(),actor_agent=Actor({'director':{'case_type':'dual_side'}}),
            observation_dir=self.root/'saved').run(max_steps=2)
        self.assertEqual(set(metadata[0]['cameras']),{'ws_front_geometry'})
        for ego,actor in zip(ego_seen,actor_seen):
            self.assertEqual(ego['image_view'],'ws_front_geometry')
            self.assertNotIn('world_scenario',ego)
            self.assertNotIn('rear_traffic',ego)
            self.assertNotIn('actor_controls',ego)
            self.assertIn('world_scenario',actor)
            self.assertIn('actor_controls',actor)
            self.assertNotEqual(ego['image_jpeg_base64'],actor['image_jpeg_base64'])
            self.assertEqual(ego['observation_backend']['history_times_s'][-1],ego['time_s'])
        self.assertNotEqual(ego_seen[0]['image_jpeg_base64'],ego_seen[1]['image_jpeg_base64'])
        saved=json.loads((self.root/'saved/000000.json').read_text())
        self.assertEqual(saved,ego_seen[0])

    def test_ws_has_no_world_model_dependency_and_full_frozen_replay_matches(self):
        dest=self.root/'case';dest.mkdir()
        self.cfg['scenario']['ego_motion_model']='legacy'
        # A broken WM deployment must have no influence on WS execution.
        self.cfg['world_model']={'factory':'must_not_import:invalid'}
        (dest/'config.json').write_text(json.dumps(self.cfg))
        actor=ReferenceCompositionAgent({'director':{'case_type':'dual_side'}})
        with patch('closed_loop.simulation.environment.ProcessBackend',side_effect=AssertionError('WM called')):
            metrics=run_ws(self.cfg,dest,ego_agent=ConstantAgent(),actor_agent=actor)
        self.assertTrue(metrics['numeric_replay']['verified'])
        self.assertEqual(metrics['world_model_calls'],0)
        saved=json.loads((dest/'ws_run/episode.json').read_text())
        self.assertEqual(saved['config']['ego_motion_model'],'smooth_v3')
        self.assertEqual(saved['config']['background_traffic_version'],7)
        self.assertEqual(saved['config']['road_height_version'],1)
        self.assertAlmostEqual(metrics['duration_s'],16/30)
        self.assertEqual(len(json.loads((dest/'ws_run/trajectory_30hz.json').read_text())),17)
        self.assertTrue((dest/'scenario_evolution.mp4').is_file())
        wm={'factory':'closed_loop.model_adapters.backends:create_identity_backend','python':str(Path(__import__('sys').executable)),
            'python_path':[str(ROOT)],'working_dir':str(ROOT),'environment':{},'settings':{},
            'width_px':960,'height_px':540,'condition_period_s':1/30,'history_frames':16,'timeout_s':30.}
        render_frozen_ws(dest,self.root/'identity_render',wm_config=wm,export_video=False)
        verified=json.loads((self.root/'identity_render/ws_replay_verification.json').read_text())
        self.assertTrue(verified['verified']);self.assertEqual(verified['policy_calls'],0)

    def test_harness_ego_runs_online_with_harness_actors_and_exact_replay(self):
        from closed_loop.harness_runtime.harness_ego import HarnessEgo
        from closed_loop.actors.harness_actor import HarnessActor
        self.cfg['ws_observation']={'ego_view':'front_geometry','ego_policy':'harness'}
        self.cfg.setdefault('actor_agent',{}).setdefault('settings',{})['actor_policy']='harness'
        seen=[]
        def decide_ego(observation):
            seen.append(copy.deepcopy(observation))
            return dict(seq=observation['seq'],target_speed=4.,duration=.5,lateral_offset=0.,
                        stop_at=None,guard='all',note='test current state')
        def decide_actor(observation):
            low,high=observation['self']['lateral_offset_limits_m']
            return dict(seq=observation['seq'],target_speed=3.,duration=.5,
                        lateral_offset=float(np.clip(observation['self']['lateral_offset_m'],low,high)),
                        stop_at=None,guard='lead',note='test actor current state')
        dest=self.root/'harness_both';dest.mkdir()
        with patch.object(HarnessEgo,'decide',side_effect=decide_ego), \
                patch.object(HarnessActor,'decide',side_effect=decide_actor):
            metrics=run_ws(self.cfg,dest,model='gpt-6-astra')
        self.assertTrue(seen)
        self.assertTrue(all('event_actor' not in body for obs in seen for body in obs['objects']))
        self.assertTrue(metrics['numeric_replay']['verified'])
        self.assertEqual(metrics['ego_policy'],'harness')
        self.assertEqual(metrics['actor_policy'],'harness')
        self.assertEqual(metrics['ego_view'],'harness_oracle')
        self.assertEqual(metrics['front_geometry_purpose'],'human_review')
        self.assertIn('no future plans',metrics['policy_input'])
        self.assertTrue((dest/'ws_run/ego_model_calls/executor_ticks.json').exists())

    def test_actor_model_and_channel_override_do_not_change_ego(self):
        dest=self.root/'separate_actor';dest.mkdir()
        actors=ReferenceCompositionAgent({'director':{'case_type':'dual_side'}})
        metrics=run_ws(self.cfg,dest,model='gpt-6-astra',ego_agent=ConstantAgent(),
            actor_agent=actors,actor_model='gpt-6-luna',actor_config_prefix='DV_ACTOR')
        config=json.loads((dest/'config_ws.json').read_text())
        self.assertEqual(config['agent']['settings']['model'],'gpt-6-astra')
        self.assertEqual(config['agent']['settings']['config_prefix'],'DRIVING')
        self.assertEqual(config['actor_agent']['settings']['model'],'gpt-6-luna')
        self.assertEqual(config['actor_agent']['settings']['config_prefix'],'DV_ACTOR')
        self.assertEqual(metrics['models'],{'ego':'gpt-6-astra','actor':'gpt-6-luna'})

    def test_ego_channel_can_be_overridden_independently_of_actor(self):
        dest=self.root/'separate_ego';dest.mkdir()
        actors=ReferenceCompositionAgent({'director':{'case_type':'dual_side'}})
        metrics=run_ws(self.cfg,dest,model='gpt-6-luna',ego_config_prefix='DV_REFERENCE',
            ego_agent=ConstantAgent(),actor_agent=actors,
            actor_model='gpt-6-astra',actor_config_prefix='DRIVING')
        config=json.loads((dest/'config_ws.json').read_text())
        self.assertEqual(config['agent']['settings']['model'],'gpt-6-luna')
        self.assertEqual(config['agent']['settings']['config_prefix'],'DV_REFERENCE')
        self.assertEqual(config['actor_agent']['settings']['model'],'gpt-6-astra')
        self.assertEqual(config['actor_agent']['settings']['config_prefix'],'DRIVING')
        self.assertEqual(metrics['models'],{'ego':'gpt-6-luna','actor':'gpt-6-astra'})

    def test_unversioned_legacy_ws_keeps_original_traffic_during_front_render(self):
        dest=self.root/'legacy';dest.mkdir()
        self.cfg['scenario']['background_traffic_version']=1
        (dest/'config.json').write_text(json.dumps(self.cfg))
        # Materialize an actual old-version episode directly. Fresh run_ws
        # intentionally upgrades old source configs to the current dynamics.
        env=WorldScenarioEnv(self.cfg['scenario'],dest/'ws_run')
        try:
            AgentRunner(env,ConstantAgent(),actor_agent=ReferenceCompositionAgent(
                {'director':{'case_type':'dual_side'}})).run(max_steps=2)
            env.save_episode(dest/'ws_run')
        finally:env.close()
        path=dest/'ws_run/episode.json'
        episode=json.loads(path.read_text())
        episode['config'].pop('background_traffic_version')
        path.write_text(json.dumps(episode))
        replay,verified=replay_episode(path)
        self.assertTrue(verified['verified'])
        self.assertEqual(replay.config.background_traffic_version,1)
        wm={'factory':'closed_loop.model_adapters.backends:create_identity_backend',
            'python':str(Path(__import__('sys').executable)), 'python_path':[str(ROOT)],
            'working_dir':str(ROOT),'environment':{},'settings':{},'width_px':960,
            'height_px':540,'condition_period_s':1/30,'history_frames':16,'timeout_s':30.}
        render_frozen_ws(dest,self.root/'legacy_render',wm_config=wm,export_video=False)
        rendered=json.loads((self.root/'legacy_render/episode.json').read_text())
        self.assertEqual(rendered['config']['background_traffic_version'],1)
        self.assertEqual(rendered['scene_id'],episode['scene_id'])
        self.assertEqual(len(rendered['records']),len(episode['records']))
        # An explicit version or an altered source must still fail the hash check.
        episode['config']['background_traffic_version']=2
        path.write_text(json.dumps(episode))
        with self.assertRaisesRegex(ValueError,'scene assets or roster'):
            replay_episode(path)
        episode['config'].pop('background_traffic_version')
        episode['config']['initial_speed_mps']+=.5
        path.write_text(json.dumps(episode))
        with self.assertRaisesRegex(ValueError,'scene assets or roster'):
            replay_episode(path)

    def test_delayed_actor_does_not_receive_current_ws_pixels_or_kinematics(self):
        env=WorldScenarioEnv(self.cfg['scenario'],self.root/'delay_run');self.addCleanup(env.close)
        obs,_=env.reset()
        current=copy.deepcopy(env.history[0]);current['time_s']=1.
        current['observation']['ego']['speed_mps']=99.
        env.history.append(current)
        aid=next(iter(env.labels))
        settings={'log_dir':str(self.root/'calls'),'rear_delays_s':{aid:.75}}
        agent=WSActorAgent(settings);agent.bind_environment(env);agent.reset(env.interface_metadata())
        public=observation_for_agent(obs);public['time_s']=1.
        public=env.composed_actor_observation(public)
        seen=[]
        class FakeChunk:
            def __init__(self,settings):pass
            def reset(self,metadata):pass
            def act(self,o):
                seen.append(o)
                return {'actor_id':o['actor_control']['actor_id'],'acceleration_mps2':0.,'lateral_speed_mps':0.}
        with patch('closed_loop.agents.chunk_actor_agent.ChunkActorAgent',FakeChunk):agent.act(public)
        delayed=next(o for o in seen if o['actor_control']['actor_id']==aid)
        self.assertEqual(delayed['perception']['perceived_time_s'],0.)
        self.assertNotEqual(delayed['ego']['speed_mps'],99.)
        self.assertEqual(delayed['world_scenario']['time_s'],0.)
        self.assertTrue(delayed['image_jpeg_base64'])


if __name__=='__main__':unittest.main()
