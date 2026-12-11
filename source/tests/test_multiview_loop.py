"""Multi-camera feedback must follow executed actions and hide actor truth."""
import copy
from contextlib import nullcontext
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from benchmark_interfaces import MultiViewObservation
from closed_loop.evaluation.multiview import WAYMO_VIEWS,evaluate_case,DiagnosticPolicy
from closed_loop.runtime.artifacts import write,read


class Core:
    def __init__(self):
        self.config=SimpleNamespace(dt_s=.25,physics_dt_s=.05,duration_s=.5,
            max_accel_mps2=4.,max_brake_mps2=8.,max_lateral_speed_mps=1.2)
        self.episode_id='probe';self.bundle={};self.route_s=[0.,100.]
        self.reset()
    def reset(self):
        self.time_s=0.;self.ego_s=0.;self.speed=6.;self.done=False;self.truncated=False;self.terminated=False
        self.collisions=[];self.records=[dict(time_s=0.,ego=dict(route_s_m=0.))]
    @property
    def observation_id(self):return f't-{self.time_s}'
    def interface_metadata(self):return dict(limits={})
    def observe(self):return dict(ego=dict(speed_mps=self.speed,route_s_m=self.ego_s),navigation={},
        actors=['PRIVATE'],world_scenario={'director':'PRIVATE'},time_s=self.time_s)
    def world_state(self,camera):return dict(time_s=self.time_s,
        ego=dict(speed_mps=self.speed,route_s_m=self.ego_s,position_xy_m=[self.ego_s,0.],heading_xy=[1.,0.]),
        actors=[dict(actor_id='actor',position_xy_m=[4.,2.])])
    def step(self,action,actor_action=None,on_physics_step=None):
        self.last_action=action
        for _ in range(round(self.config.dt_s/self.config.physics_dt_s)):
            dt=self.config.physics_dt_s
            self.speed+=action['acceleration_mps2']*dt;self.ego_s+=self.speed*dt;self.time_s+=dt
            on_physics_step(self)
            if self.terminated:break
        self.truncated=self.time_s>=self.config.duration_s-1e-8;self.done=self.truncated or self.terminated
        self.records.append(dict(time_s=self.time_s,actor_action=copy.deepcopy(actor_action),ego=dict(route_s_m=self.ego_s)))
    def info(self):return dict(collision=bool(self.collisions),collisions=self.collisions)
    def save_episode(self,path):write(path/'episode.json',{});return path/'episode.json'


class Actors:
    def reset(self,metadata):pass
    def act(self,observation):return None


class CollisionCore(Core):
    def __init__(self,at_s,peer=False):self.at_s=at_s;self.peer=peer;super().__init__()
    def step(self,action,actor_action=None,on_physics_step=None):
        def capture(env):
            if not self.collisions and self.time_s>=self.at_s-1e-8:
                contact=dict(actor_id='actor',time_s=self.time_s)
                if self.peer:contact.update(other_actor_id='background',kind='controlled_actor_contact')
                self.collisions.append(contact)
                if not self.config.benchmark_continue_after_collision and not (self.peer and self.config.benchmark_ego_collision_only):
                    self.terminated=True
            on_physics_step(env)
        return super().step(action,actor_action=actor_action,on_physics_step=capture)


class Renderer:
    generated=False
    def __init__(self,path,offset=0):self.path=path;self.offset=offset;self.calls=[]
    def reset(self,metadata):self.metadata=metadata
    def generate(self,states,cameras):
        self.calls.append(copy.deepcopy(states));t=states[-1]['time_s']+self.offset
        return MultiViewObservation(t,{name:dict(time_s=t,image_path=str(self.path),
            intrinsics=camera['intrinsics'],sensor_to_ego=camera['sensor_to_ego']) for name,camera in cameras.items()},
            {'actors':'PRIVATE'},{'plan':'PRIVATE'})


class Observer(DiagnosticPolicy):
    def __init__(self,acceleration):
        super().__init__(dict(acceleration_mps2=acceleration));self.observed=[]
        self.executed=[];self.camera_history=[]
    def reset(self,metadata):self.metadata=metadata
    def observe_executed_ego(self,t,ego):self.executed.append((t,copy.deepcopy(ego)))
    def observe_camera(self,t,views):self.camera_history.append((t,copy.deepcopy(views)))
    def act(self,observation):
        self.observed.append(copy.deepcopy(observation));return super().act(observation)


class MultiviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.image=self.root/'image.png';Image.new('RGB',(32,24)).save(self.image)
        self.source=self.root/'source.json';write(self.source,dict(records=[dict(ego=dict(route_s_m=0.))]))
        self.profile=self.root/'profile.json'
        names=['CAM_'+name.upper() for name in WAYMO_VIEWS]
        write(self.profile,dict(camera_order=names,calibration={name:dict(intrin=[[20,0,16],[0,20,12],[0,0,1]],
            native_size=[32,24],extrin=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],rgb=str(self.image)) for name in names}))

    def run_loop(self,acceleration=0.,offset=0.,timing=None,actors=None,renderer=None,duration=.5,debuff=None,
                 core=None,encode_video=False,initialization=None,actor_mode='recorded'):
        core=core or Core();renderer=renderer or Renderer(self.image,offset);policy=Observer(acceleration)
        manifest=dict(id='test-case',source_episode=str(self.source),multiview_camera_profile=str(self.profile),
            ego_debuff=debuff,evaluation_initialization=initialization)
        def create(config,**kwargs):core.config=config;return core
        with patch('closed_loop.simulation.driving_replay.replay_environment',return_value=core),\
             patch('closed_loop.simulation.interactive_env.create_interactive_env',side_effect=create),\
             patch('closed_loop.simulation.rollout_inputs.evaluation_scenario',return_value=(dict(dt_s=.25,physics_dt_s=.05,
                 duration_s=duration,benchmark_continue_after_collision=True),{})),\
             patch('closed_loop.simulation.rollout_inputs.recorded_actors',return_value=actors or Actors()),\
             patch('closed_loop.evaluation.benchmark_actors.OnlineBenchmarkActors',return_value=actors or Actors()),\
             (nullcontext() if encode_video else patch('closed_loop.evaluation.multiview.write_timed_video')):
            result=evaluate_case(dict(case=manifest,output_dir=str(self.root/'out'),views=WAYMO_VIEWS,timing=timing,
                actor_mode=actor_mode),policy,renderer)
        return result,policy,renderer

    def test_speed_variant_is_applied_before_reset_and_recorded_separately(self):
        class SpeedCore(Core):
            @property
            def ego_speed(self):return self.speed
            def reset(self):
                super().reset()
                self.speed=getattr(self.config,'initial_speed_mps',None) or 6.
        original=SpeedCore()
        result,policy,_=self.run_loop(core=original,initialization=dict(initial_speed_mps=4.,reason='recorded speed'))
        self.assertEqual(policy.observed[0].ego['speed_mps'],4.)
        adjustment=read(self.root/'out/session.json')['runtime_adjustments']['initial_speed_mps']
        self.assertEqual(adjustment,dict(source=6.,evaluation=4.,reason='recorded speed'))
        self.assertEqual(result['evaluation_initialization']['initial_speed_mps'],4.)
        self.assertEqual(read(self.source),dict(records=[dict(ego=dict(route_s_m=0.))]))

    def test_ego_contact_stops_physics_policy_and_rendering_including_partial_chunks(self):
        class BlockRenderer(Renderer):
            block_mode=True;camera_period_s=.05
            def next_control_period_s(self):return .9
            def generate_block(self,states,cameras):return [self.generate(states,cameras)]
        for block in (False,True):
            with self.subTest(block=block):
                renderer=BlockRenderer(self.image) if block else Renderer(self.image)
                core=CollisionCore(.1)
                result,policy,_=self.run_loop(core=core,renderer=renderer,duration=1.,
                    timing=dict(camera_period_s=.05,policy_period_s=.25,physics_period_s=1/60))
                self.assertFalse(core.config.benchmark_continue_after_collision)
                self.assertAlmostEqual(result['elapsed_s'],.1)
                self.assertTrue(result['collision']);self.assertFalse(result['completed']);self.assertFalse(result['success'])
                self.assertEqual(result['status'],'completed')
                self.assertEqual(result['termination_reason'],'ego_collision')
                self.assertEqual(len(policy.observed),1)
                self.assertEqual(len(renderer.calls),1 if block else 2)
                self.assertTrue(all(t<.1-1e-8 for t in result['observation_times_s']))
                self.assertEqual(read(self.root/'out/result.json')['contacts'],core.collisions)
                scoring=read(self.root/'out/scoring_input.json')
                self.assertEqual(scoring['episode_id'],result['episode_id'])
                self.assertEqual(len(scoring['records']),7)
                bracket=scoring['impact_evidence']['records']
                self.assertAlmostEqual(bracket[0]['time_s'],.1-1/60)
                self.assertAlmostEqual(bracket[1]['time_s'],.1)
                self.assertEqual(bracket[1]['actor_position_xy_m'],[4.,2.])

    def test_peer_collision_is_logged_without_failing_or_stopping_ego(self):
        result,policy,renderer=self.run_loop(core=CollisionCore(.1,peer=True))
        self.assertAlmostEqual(result['elapsed_s'],.5)
        self.assertFalse(result['collision']);self.assertTrue(result['success'])
        self.assertTrue(result['non_ego_collision']);self.assertEqual(result['contacts'],[])
        self.assertEqual(len(result['non_ego_contacts']),1)
        self.assertEqual(len(policy.observed),2);self.assertEqual(len(renderer.calls),3)
        self.assertIsNone(read(self.root/'out/scoring_input.json')['impact_evidence'])

    def test_collision_before_second_image_saves_real_video_and_failure_result(self):
        import av
        result,policy,renderer=self.run_loop(core=CollisionCore(.05),encode_video=True)
        self.assertEqual(result['observation_times_s'],[0.])
        self.assertEqual(result['status'],'completed');self.assertFalse(result['success'])
        for path in result['videos'].values():
            with av.open(path) as container:
                stream=container.streams.video[0]
                self.assertEqual(len(list(container.decode(video=0))),1)
                self.assertAlmostEqual(float(stream.duration*stream.time_base),.05,places=5)

    def test_assigned_braking_debuff_limits_executed_deceleration(self):
        result,policy,renderer=self.run_loop(-8.,debuff=dict(enabled=True,kind='reduced_braking',
            parameters=dict(max_brake_mps2=3.)))
        self.assertTrue(all(r['action']['acceleration_mps2']==-3. for r in result['policy_receipts']))
        self.assertAlmostEqual(renderer.calls[-1][-1]['ego']['speed_mps'],4.5)
        self.assertEqual(result['ego_debuff']['kind'],'reduced_braking')

    def test_latency_executes_mid_chunk_without_waiting_for_next_policy_call(self):
        import json
        class BlockRenderer(Renderer):
            block_mode=True;camera_period_s=.05
            def next_control_period_s(self):return .9
            def generate_block(self,states,cameras):return [self.generate(states,cameras)]
        for block in [False,True]:
            renderer=BlockRenderer(self.image) if block else Renderer(self.image)
            result,policy,_=self.run_loop(-2.,duration=1.2,renderer=renderer,
                timing=dict(camera_period_s=.05,policy_period_s=.25,physics_period_s=1/60),
                debuff=dict(enabled=True,kind='control_latency',parameters=dict(delay_s=.8)))
            rows=[json.loads(line) for line in (self.root/'out/ego_impairments/execution.jsonl').read_text().splitlines()]
            braking=[row for row in rows if row['execution_action']['acceleration_mps2']<0]
            self.assertAlmostEqual(braking[0]['time_s'],.8)
            self.assertEqual(braking[0]['source_time_s'],0.)
            self.assertAlmostEqual(renderer.calls[-1][-1]['ego']['speed_mps'],5.2)
            if block:self.assertAlmostEqual(policy.observed[1].time_s,.9)

    def test_actions_change_next_five_view_observations_without_private_context(self):
        coast,_,_=self.run_loop()
        brake,policy,renderer=self.run_loop(-4.)
        self.assertLess(brake['progress_m'],coast['progress_m'])
        self.assertEqual(len(renderer.calls),3)
        self.assertEqual(renderer.calls[1][-1]['time_s'],policy.observed[1].time_s)
        self.assertEqual(renderer.calls[1][0]['time_s'],.05)
        self.assertEqual(renderer.calls[0][0]['actors'][0]['actor_id'],'actor')
        self.assertEqual(len(policy.observed[1].views),5)
        self.assertLess(policy.observed[1].ego['speed_mps'],6.)
        self.assertNotIn('actors',policy.observed[0].ego)
        self.assertNotIn('plan',policy.observed[0].navigation)
        self.assertNotIn('initial_bundle',policy.metadata)
        self.assertEqual(policy.metadata['case_id'],'test-case')
        self.assertEqual([round(t,5) for t,_ in policy.executed],[0.,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5])
        self.assertTrue(all('actors' not in ego for _,ego in policy.executed))
        self.assertTrue(brake['diagnostic']);self.assertFalse(brake['generated'])

    def test_future_render_is_error_not_policy_failure(self):
        with self.assertRaisesRegex(ValueError,'past/future'):self.run_loop(offset=.1)
        value=read(self.root/'out/result.json')
        self.assertEqual(value['status'],'error');self.assertIsNone(value['collision'])

    def test_twenty_hz_cameras_and_four_hz_policy_have_separate_executed_clocks(self):
        result,policy,renderer=self.run_loop(timing=dict(camera_period_s=.05,policy_period_s=.25,physics_period_s=1/60))
        np=__import__('numpy')
        np.testing.assert_allclose(result['observation_times_s'],np.arange(11)/20,atol=1e-8)
        np.testing.assert_allclose([o.time_s for o in policy.observed],[0.,.25],atol=1e-8)
        self.assertEqual(len(renderer.calls),11)
        self.assertEqual(len(renderer.calls[1]),3)
        self.assertEqual(result['decision_period_s'],.25)
        self.assertTrue(all(o.control_period_s==.25 for o in policy.observed))
        self.assertEqual(result['camera_period_s'],.05)

    def test_saved_actor_takeovers_keep_the_original_eight_thirtieths_boundary(self):
        class RecordedActors(Actors):
            def __init__(self):self.actions=[]
            def entry_at(self,t):return dict(start_s=0. if t<8/30-1e-8 else 8/30)
            def act(self,observation):
                value=dict(valid_for_s=8/30,director_update={'changes':[]})
                self.actions.append((observation['time_s'],value))
                return value
        actors=RecordedActors()
        self.run_loop(timing=dict(camera_period_s=.05,policy_period_s=.25,physics_period_s=1/60),actors=actors)
        takeovers=[t for t,a in actors.actions if 'director_update' in a]
        self.assertEqual(len(takeovers),2)
        self.assertAlmostEqual(takeovers[0],0.)
        self.assertAlmostEqual(takeovers[1],8/30)
        self.assertTrue(all(a['valid_for_s']==1/60 for _,a in actors.actions))

    def test_full_chunk_feedback_keeps_all_camera_frames_and_only_executed_conditions(self):
        from closed_loop.simulation.state_sampling import sample_executed_states
        class BlockRenderer(Renderer):
            block_mode=True;camera_period_s=.05
            def __init__(self,path):super().__init__(path);self.states=[];self.last=-1.
            def next_control_period_s(self):return .9 if len(self.calls)<=1 else .8
            def generate_block(self,states,cameras):
                self.calls.append(copy.deepcopy(states));self.states.extend(states)
                sampled=sample_executed_states(self.states,20)
                output=[]
                for state in sampled:
                    if state['time_s']<=self.last+1e-7:continue
                    self.last=state['time_s']
                    output.append(MultiViewObservation(self.last,{name:dict(time_s=self.last,image_path=str(self.path),
                        intrinsics=c['intrinsics'],sensor_to_ego=c['sensor_to_ego']) for name,c in cameras.items()},{},{}))
                return output
        renderer=BlockRenderer(self.image)
        result,policy,_=self.run_loop(acceleration=-2.,renderer=renderer,duration=1.8)
        np=__import__('numpy')
        np.testing.assert_allclose(result['observation_times_s'],np.arange(37)/20,atol=1e-8)
        np.testing.assert_allclose([o.time_s for o in policy.observed],[0.,.9,1.7],atol=1e-8)
        np.testing.assert_allclose([o.control_period_s for o in policy.observed],[.9,.8,.1],atol=1e-8)
        self.assertEqual(len(renderer.calls),4)
        np.testing.assert_allclose([t for t,_ in policy.camera_history],np.arange(37)/20,atol=1e-8)
        for conditions,boundary in zip(renderer.calls,[0.,.9,1.7,1.8]):
            self.assertTrue(all(s['time_s']<=boundary+1e-7 for s in conditions))
        self.assertLess(policy.observed[-1].ego['speed_mps'],policy.observed[0].ego['speed_mps'])
        self.assertIsNone(result['decision_period_s'])

    def test_online_actor_ticks_do_not_split_full_video_chunks(self):
        from closed_loop.simulation.state_sampling import sample_executed_states
        import numpy as np
        class OnlineActors(Actors):
            def __init__(self):self.receipts=[];self.tick=0
            def act(self,observation):
                if observation['time_s']>=self.tick*.25-1e-7:
                    self.receipts.append(observation['time_s']);self.tick+=1
                return None
        class Blocks(Renderer):
            block_mode=True;camera_period_s=.05
            def __init__(self,path):super().__init__(path);self.states=[];self.last=-1.
            def next_control_period_s(self):return .9 if len(self.calls)<=1 else .8
            def generate_block(self,states,cameras):
                self.calls.append(copy.deepcopy(states));self.states.extend(states);output=[]
                for state in sample_executed_states(self.states,20):
                    if state['time_s']<=self.last+1e-7:continue
                    self.last=state['time_s']
                    output.append(MultiViewObservation(self.last,{name:dict(time_s=self.last,
                        image_path=str(self.path),intrinsics=c['intrinsics'],sensor_to_ego=c['sensor_to_ego'])
                        for name,c in cameras.items()},{},{}))
                return output
        actors=OnlineActors();renderer=Blocks(self.image)
        result,policy,_=self.run_loop(actors=actors,renderer=renderer,duration=1.8,actor_mode='online')
        np.testing.assert_allclose([r[-1]['time_s'] for r in renderer.calls],[0.,.9,1.7,1.8],atol=1e-8)
        np.testing.assert_allclose(actors.receipts,np.arange(8)*.25,atol=1e-8)
        np.testing.assert_allclose([o.time_s for o in policy.observed],[0.,.9,1.7],atol=1e-8)
        self.assertEqual(result['actor_decision_count'],8)
        self.assertEqual(result['actor_protocol']['mode'],'online')

    def test_temporal_camera_cache_receives_faulted_intermediate_images(self):
        from closed_loop.simulation.state_sampling import sample_executed_states
        import numpy as np
        Image.new('RGB',(32,24),'white').save(self.image)
        class BlockRenderer(Renderer):
            block_mode=True;camera_period_s=.05
            def __init__(self,path):super().__init__(path);self.states=[];self.last=-1.
            def next_control_period_s(self):return .25
            def generate_block(self,states,cameras):
                self.calls.append(copy.deepcopy(states));self.states.extend(states);result=[]
                for state in sample_executed_states(self.states,20):
                    if state['time_s']<=self.last+1e-8:continue
                    self.last=state['time_s']
                    result.append(MultiViewObservation(self.last,{name:dict(time_s=self.last,image_path=str(self.path),
                        intrinsics=c['intrinsics'],sensor_to_ego=c['sensor_to_ego']) for name,c in cameras.items()},{},{}))
                return result
        result,policy,_=self.run_loop(renderer=BlockRenderer(self.image),debuff=dict(enabled=True,
            kind='sensor_degradation',parameters=dict(sensor=dict(mode='blackout',views=['front'],start_s=.1,end_s=.3))))
        self.assertEqual(len(policy.camera_history),11)
        for t,views in policy.camera_history:
            front=np.array(Image.open(views['front']['image_path']))
            self.assertEqual(bool(front.any()),not (.1-1e-8<=t<.3-1e-8))
            self.assertTrue(np.array(Image.open(views['front_left']['image_path'])).any())
        self.assertFalse(np.array(Image.open(policy.observed[1].views['front']['image_path'])).any())
        self.assertTrue(np.array(Image.open(self.image)).all())

    def test_opendwm_four_hz_blocks_feedback_at_each_fifth_camera_frame(self):
        from closed_loop.simulation.state_sampling import sample_executed_states
        class FourHzRenderer(Renderer):
            block_mode=True;camera_period_s=.05
            def __init__(self,path):super().__init__(path);self.states=[];self.last=-1.
            def next_control_period_s(self):return .25
            def generate_block(self,states,cameras):
                self.calls.append(copy.deepcopy(states));self.states.extend(states)
                result=[]
                for state in sample_executed_states(self.states,20):
                    if state['time_s']<=self.last+1e-7:continue
                    self.last=state['time_s']
                    result.append(MultiViewObservation(self.last,{name:dict(time_s=self.last,image_path=str(self.path),
                        intrinsics=c['intrinsics'],sensor_to_ego=c['sensor_to_ego']) for name,c in cameras.items()},{},{}))
                return result
        renderer=FourHzRenderer(self.image)
        result,policy,_=self.run_loop(renderer=renderer,duration=1.)
        np=__import__('numpy')
        np.testing.assert_allclose(result['observation_times_s'],np.arange(21)/20,atol=1e-8)
        np.testing.assert_allclose([o.time_s for o in policy.observed],[0.,.25,.5,.75],atol=1e-8)
        self.assertEqual(len(renderer.calls),5)
        self.assertEqual(result['decision_period_s'],.25)
        self.assertTrue(all(o.control_period_s==.25 for o in policy.observed))

    def test_camera_sampler_retains_last_tick_despite_float_roundoff(self):
        from closed_loop.simulation.state_sampling import sample_executed_states
        sampled=sample_executed_states([dict(time_s=0.,ego={},actors=[]),
            dict(time_s=.5-1e-15,ego={},actors=[])],20)
        self.assertEqual(len(sampled),11);self.assertEqual(sampled[-1]['time_s'],.5)

    def test_opendwm_resize_preserves_calibration_for_stretched_input(self):
        import numpy as np
        from closed_loop.evaluation.multiview import cameras_from_profile
        from closed_loop.model_adapters.opendwm_multiview import resize_cameras
        original=cameras_from_profile(read(self.profile));cameras=resize_cameras(original)
        self.assertEqual(cameras['front']['height_px'],256)
        expected=np.asarray(original['front']['intrinsics_matrix']);expected[1]*=256/original['front']['height_px']
        np.testing.assert_allclose(cameras['front']['intrinsics_matrix'],expected)

    def test_astra_adapter_sends_all_current_images_without_private_state(self):
        from closed_loop.evaluation.multiview_policy import AstraMultiViewPolicy
        from closed_loop.evaluation.multiview import cameras_from_profile
        cameras=cameras_from_profile(read(self.profile))
        class Client:
            def __init__(self,**kwargs):pass
            def reset(self,metadata):self.interface=metadata
            def act(self,observation):self.observation=observation;return {}
        with patch('closed_loop.evaluation.multiview_policy.VLMDrivingAgent',Client):
            policy=AstraMultiViewPolicy();policy.reset(dict(output_dir=str(self.root),cameras=cameras,limits={},control_period_s=.25))
            observation=MultiViewObservation(.9,{name:dict(image_path=str(self.image),time_s=.9,
                intrinsics=c['intrinsics'],sensor_to_ego=c['sensor_to_ego']) for name,c in cameras.items()},
                dict(speed_mps=20.),{},'obs-.9',.8)
            policy.act(observation)
        sent=policy.agent.observation
        self.assertEqual(set(sent['images']),set(WAYMO_VIEWS))
        self.assertTrue(all(v['data'] for v in sent['images'].values()))
        self.assertEqual(sent['navigation']['target_speed_mps'],20.)
        self.assertEqual(policy.agent.interface['control_period_s'],.8)
        self.assertNotIn('actors',sent)
        self.assertNotIn('source_image_path',policy.agent.interface['cameras']['front'])


if __name__=='__main__':unittest.main()
