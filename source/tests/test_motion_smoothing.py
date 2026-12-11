"""Vehicle motion stays continuous through turns, lane arrival and stopping."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from closed_loop.simulation.motion_smoothing import SmoothPath, advance_lane
from closed_loop.simulation.interactive_env import InteractiveConfig, InteractiveEgoEnv, create_interactive_env
from closed_loop.simulation.driving_replay import replay_episode


class MotionSmoothingTests(unittest.TestCase):
    def vehicle(self):
        return {'s0':0., 'offset':-3., 'direction':1.,
            'initial_xyz_m':[0.,-3.,0.], 'appearance':{'length_m':4.6}}

    def state(self):
        return {'position_xy':[0.,-3.], 'heading_xy':[1.,0.],
            'lateral_speed':0., 'steering_rad':0.}

    def test_lane_arrival_does_not_snap_heading_or_pin_to_short_route(self):
        vehicle=self.vehicle();state=self.state();station=0.;history=[]
        route=np.array([[0.,0.],[2.,0.]]);arc=np.array([0.,2.]);dt=1/30
        for _ in range(180):
            old=copy.deepcopy(state)
            station+=advance_lane(state,vehicle,{'lateral_speed_mps':1.2},8.,8.*dt,dt,
                route,arc,station,0.)
            p=np.array(old['position_xy']);q=np.array(state['position_xy'])
            h=np.array(old['heading_xy']);g=np.array(state['heading_xy'])
            angle=np.arctan2(h[0]*g[1]-h[1]*g[0],h@g)
            self.assertAlmostEqual(np.linalg.norm(q-p),8.*dt*np.sinc(angle/(2*np.pi)),places=10)
            history.append(copy.deepcopy(state))
        self.assertGreater(station,40.)
        self.assertLess(abs(state['position_xy'][1]),.02)
        # Reaching the lane settles through a turn over multiple physical
        # frames, without removing the deliberate close cut-in.
        self.assertGreater(history[60]['position_xy'][1],-1.1)
        self.assertLess(max(s['position_xy'][1] for s in history),.03)
        late_yaw=np.unwrap([np.arctan2(*s['heading_xy'][::-1]) for s in history[70:]])
        self.assertLess(max(abs(np.diff(late_yaw))),np.deg2rad(1.))

    def test_zero_distance_preserves_body_pose_even_when_command_changes(self):
        state=self.state();state.update(heading_xy=[np.cos(.2),np.sin(.2)],steering_rad=.3)
        initial=copy.deepcopy(state)
        for _ in range(30):
            advance_lane(state,self.vehicle(),{'lateral_speed_mps':-1.2},0.,0.,1/30,
                np.array([[0.,0.],[2.,0.]]),np.array([0.,2.]),0.,0.)
        np.testing.assert_allclose(state['position_xy'],initial['position_xy'],atol=1e-12)
        np.testing.assert_allclose(state['heading_xy'],initial['heading_xy'],atol=1e-12)

    def test_oncoming_vehicle_keeps_its_direction_while_contesting_space(self):
        state=self.state();state['heading_xy']=[-1.,0.]
        vehicle=self.vehicle();vehicle['direction']=-1.
        station=0.
        for _ in range(90):
            station+=advance_lane(state,vehicle,{'lateral_speed_mps':1.2},6.,.2,1/30,
                np.array([[0.,0.],[2.,0.]]),np.array([0.,2.]),station,0.)
        self.assertLess(state['position_xy'][0],-16.)
        self.assertGreater(state['position_xy'][1],-1.)
        self.assertLess(state['heading_xy'][0],-.9)

    def test_spline_preserves_initial_pose_and_traverses_corners_by_arc_length(self):
        points=np.array([[0.,0.,2.],[4.,0.,2.4],[8.,3.,2.8],[13.,3.,3.3]])
        path=SmoothPath(points,[1.,0.])
        p,h=path.pose(0.)
        np.testing.assert_allclose(p,points[0],atol=1e-12)
        np.testing.assert_allclose(h,[1.,0.],atol=1e-12)
        positions=[];headings=[]
        for station in np.linspace(0.,path.length,1000):
            p,h=path.pose(station);positions.append(p);headings.append(h)
        positions=np.array(positions);headings=np.array(headings)
        yaw=np.unwrap(np.arctan2(headings[:,1],headings[:,0]))
        self.assertLess(max(abs(np.diff(yaw))),.02)
        travelled=np.linalg.norm(np.diff(positions[:,:2],axis=0),axis=1).sum()
        self.assertAlmostEqual(travelled,path.length,places=3)
        np.testing.assert_allclose(positions[-1],points[-1],atol=1e-12)


class EgoSmoothingTests(unittest.TestCase):
    def env(self, **kwargs):
        return InteractiveEgoEnv(InteractiveConfig(sample_id='synthetic_straight',ego_motion_model='smooth_v3',
            initial_speed_mps=8., duration_s=4., dt_s=8/30, physics_dt_s=1/30,
            observation_view=None, benchmark_continue_after_collision=True, **kwargs))

    def test_direction_reversal_has_continuous_pose_and_unchanged_speed_integration(self):
        env=self.env();samples=[(env.ego_position.copy(),env.ego_heading.copy())]
        def capture(core):samples.append((core.ego_position.copy(),core.ego_heading.copy()))
        for lateral in [1.2]*4+[-1.2]*4+[0.]*4:
            env.step({'acceleration_mps2':0.,'lateral_speed_mps':lateral},on_physics_step=capture)
        xy=np.array([s[0] for s in samples]);heads=np.array([s[1] for s in samples])
        angles=np.diff(np.unwrap(np.arctan2(heads[:,1],heads[:,0])))
        self.assertLess(max(abs(angles)),np.deg2rad(1.))
        np.testing.assert_allclose(np.linalg.norm(np.diff(xy,axis=0),axis=1),
            8/30*np.sinc(angles/(2*np.pi)),atol=1e-10)
        self.assertEqual(env.ego_speed,8.)

    def test_stopped_ego_keeps_pose_and_snapshot_restores_steering(self):
        env=self.env()
        env.step({'acceleration_mps2':0.,'lateral_speed_mps':1.2})
        checkpoint=json.loads(json.dumps(env.snapshot()))
        env.step({'acceleration_mps2':-2.,'lateral_speed_mps':-1.2})
        expected=env.ego_state
        env.restore(checkpoint)
        env.step({'acceleration_mps2':-2.,'lateral_speed_mps':-1.2})
        self.assertEqual(expected,env.ego_state)
        for _ in range(5):env.step({'acceleration_mps2':-8.,'lateral_speed_mps':1.2})
        self.assertEqual(env.ego_speed,0.)
        pose=(env.ego_position.copy(),env.ego_heading.copy())
        env.step({'acceleration_mps2':0.,'lateral_speed_mps':-1.2})
        np.testing.assert_array_equal(env.ego_position,pose[0])
        np.testing.assert_array_equal(env.ego_heading,pose[1])
        with tempfile.TemporaryDirectory() as tmp:
            _,check=replay_episode(env.save_episode(tmp))
            self.assertTrue(check['verified'])

    def test_crawling_ego_yaw_is_bounded_by_travel_not_lateral_command(self):
        env=InteractiveEgoEnv(InteractiveConfig(sample_id='synthetic_straight',ego_motion_model='smooth_v3',
            initial_speed_mps=.03,duration_s=2.,dt_s=8/30,physics_dt_s=1/30,
            observation_view=None,benchmark_continue_after_collision=True))
        previous=[env.ego_position.copy(),env.ego_heading.copy()]
        def capture(core):
            p,h=previous;q,g=core.ego_position,core.ego_heading
            angle=abs(np.arctan2(h[0]*g[1]-h[1]*g[0],h@g))
            self.assertLessEqual(angle,np.linalg.norm(q-p)/4.49+1e-10)
            previous[:]=[q.copy(),g.copy()]
        for lateral in [1.2,-1.2,1.2,-1.2]:
            env.step({'acceleration_mps2':0.,'lateral_speed_mps':lateral},on_physics_step=capture)
        env.step({'acceleration_mps2':-8.,'lateral_speed_mps':1.2},on_physics_step=capture)
        stopped=env.ego_state
        env.step({'acceleration_mps2':0.,'lateral_speed_mps':-1.2},on_physics_step=capture)
        self.assertEqual(stopped['position_xy_m'],env.ego_state['position_xy_m'])
        self.assertEqual(stopped['heading_xy'],env.ego_state['heading_xy'])


SOURCE=Path(__file__).resolve().parents[1]/'output/dataset_review/generation/dd347ba4685a4da4b3e364cb50fba10c/rendered_case/portable_case'


@unittest.skipUnless((SOURCE/'episode.json').is_file(),'local stationary-vehicle regression fixture absent')
class RecordedParkingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.cfg=json.loads((SOURCE/'episode.json').read_text())['config']
        plan=json.loads((SOURCE/'actor_composition.json').read_text())
        for actor in plan['actors']:actor['motion_model']='smooth_v3'
        self.plan=plan
        self.path=self.root/'actors.json';self.path.write_text(json.dumps(plan))
        self.cfg.update(background_traffic_version=3,ego_motion_model='smooth_v3',
            composed_actor_plan_path=str(self.path),duration_s=1.6)

    def command(self,env,acceleration=0.):
        return {'schema_version':'actor.actions.v1','observation_id':env.observation_id,
            'valid_for_s':env.config.dt_s,'actions':[{'actor_id':s['actor_id'],
                'acceleration_mps2':acceleration,'lateral_speed_mps':0.} for s in self.plan['actors']]}

    def test_static_curb_rows_keep_world_pose_and_replay(self):
        env=create_interactive_env(InteractiveConfig(**self.cfg));env.reset()
        static=[i for i,v in enumerate(env._roster) if v['category']=='automobile'
            and v['speed']<.05 and i not in env.multi_specs]
        self.assertGreater(len(static),10)
        first,heads=env._npc_poses()
        while not env.done:
            env.step({'acceleration_mps2':-8.,'lateral_speed_mps':1.2},actor_action=self.command(env))
            positions,headings=env._npc_poses()
            np.testing.assert_array_equal(positions[static],first[static])
            np.testing.assert_array_equal(headings[static],heads[static])
            np.testing.assert_array_equal(env.npc_speed[static],np.zeros(len(static)))
        _,check=replay_episode(env.save_episode(self.root/'episode'))
        self.assertTrue(check['verified'])

    def test_director_can_still_command_a_stationary_car_to_pull_out(self):
        env=create_interactive_env(InteractiveConfig(**self.cfg))
        parked=next(v for v in env._roster if v['category']=='automobile'
            and v['speed']==0. and 5.<v['s0']<35. and v['offset']>5.)
        self.plan['actors']=[{'actor_id':parked['id'],'mode':'route_lateral',
            'motion_model':'smooth_v3','event':'parking_exit','instruction':'pull out',
            'target_lateral_m':0.}]
        self.path.write_text(json.dumps(self.plan))
        env=create_interactive_env(InteractiveConfig(**self.cfg));i=next(iter(env.multi_specs))
        first=env._npc_poses()[0][i].copy()
        self.assertEqual(env.npc_speed[i],0.)
        while not env.done:
            env.step({'acceleration_mps2':0.,'lateral_speed_mps':0.},actor_action=self.command(env,1.))
        self.assertGreater(env.npc_speed[i],1.)
        self.assertGreater(np.linalg.norm(env._npc_poses()[0][i]-first),1.)

    def test_historical_version_two_case_still_replays(self):
        env,check=replay_episode(SOURCE/'episode.json')
        self.assertEqual(env.config.background_traffic_version,2)
        self.assertTrue(check['verified'])


if __name__=='__main__':unittest.main()
