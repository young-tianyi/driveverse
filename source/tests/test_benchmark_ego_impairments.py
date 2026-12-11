"""Check actual policy pixels and simulation-time actuation, without API calls."""
import copy
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from benchmark_interfaces import MultiViewObservation
from closed_loop.evaluation.benchmark_ego_impairments import EvaluationEgoDebuff
from closed_loop.evaluation.multiview import WAYMO_VIEWS
from closed_loop.runtime.artifacts import read


class BenchmarkEgoImpairmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def observation(self,t):
        rng=np.random.default_rng(round(t*1000))
        frame=rng.integers(1,256,(48,64,3),dtype=np.uint8)
        path=self.root/f'clean-{t}.png';cv2.imwrite(str(path),frame)
        return MultiViewObservation(t,{name:dict(time_s=t,image_path=str(path),
            intrinsics=dict(fx_px=40),sensor_to_ego=dict(translation_xyz_m=[0,0,1]))
            for name in WAYMO_VIEWS},dict(speed_mps=8),{},f'obs-{t}',.25),frame

    def test_sensor_faults_only_modify_selected_front_cameras_and_recover(self):
        for mode,views in [('downsample',['front']),('blackout',['front_left','front_right']),
                           ('freeze',['front','front_right'])]:
            with self.subTest(mode=mode):
                sensor=dict(mode=mode,views=views,start_s=1.,end_s=2.)
                if mode=='downsample':sensor['scale']=.35
                fault=EvaluationEgoDebuff(dict(enabled=True,kind='sensor_degradation',
                    parameters=dict(sensor=sensor)),self.root/mode)
                before,cached=self.observation(.75);fault.deliver(before)
                for t in [1.,1.5]:
                    public,clean=self.observation(t);saved=copy.deepcopy(public)
                    delivered=fault.deliver(public);delivered.require_views(WAYMO_VIEWS)
                    self.assertEqual(public,saved)
                    for name in WAYMO_VIEWS:
                        actual=cv2.imread(delivered.views[name]['image_path'])
                        self.assertEqual(actual.shape,clean.shape)
                        self.assertEqual(delivered.views[name]['intrinsics'],public.views[name]['intrinsics'])
                        if name not in views:
                            self.assertEqual(delivered.views[name],public.views[name])
                            np.testing.assert_array_equal(actual,clean)
                        elif mode=='blackout':self.assertFalse(actual.any())
                        elif mode=='freeze':
                            np.testing.assert_array_equal(actual,cached)
                            self.assertEqual(delivered.views[name]['image_capture_time_s'],.75)
                        else:self.assertFalse(np.array_equal(actual,clean))
                    np.testing.assert_array_equal(cv2.imread(public.views['front']['image_path']),clean)
                recovered,_=self.observation(2.)
                self.assertEqual(fault.deliver(recovered),recovered)
                self.assertTrue((fault.directory/'policy_observations/001500000/observation.json').is_file())

    def test_delay_uses_simulation_seconds_at_both_policy_frequencies(self):
        for policy_period in [.25,.8]:
            with self.subTest(period=policy_period):
                fault=EvaluationEgoDebuff(dict(enabled=True,kind='control_latency',
                    parameters=dict(delay_s=.8)),self.root/str(policy_period))
                action=dict(schema_version='driving.action.v1',observation_id='source',
                    valid_for_s=policy_period,acceleration_mps2=-3.,lateral_speed_mps=.2)
                fault.submit(action,0.)
                self.assertEqual(fault.command(.8-1/60,'current',1/60)['acceleration_mps2'],0.)
                applied=fault.command(.8,'current',1/60)
                self.assertEqual(applied['acceleration_mps2'],-3.)
                self.assertEqual(applied['observation_id'],'current')
                self.assertEqual(applied['valid_for_s'],1/60)
                self.assertEqual(action['observation_id'],'source')
                self.assertEqual(read(fault.directory/'configuration.json')['delay_units'],'simulation_seconds')


if __name__=='__main__':unittest.main()
