"""20 Hz conditions interpolate executed geometry, never slow/retime a case."""
import copy
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from closed_loop.simulation.state_sampling import sample_executed_states


class CameraSamplingTests(unittest.TestCase):
    def state(self,time_s,yaw):
        body=dict(actor_id='actor',position_xyz_m=[12*time_s,1.,0.],
            position_xy_m=[12*time_s,1.],orientation_xyzw=Rotation.from_euler('z',yaw,degrees=True).as_quat().tolist(),
            speed_mps=12.,dimensions_m=[4.,2.,1.5])
        return dict(time_s=time_s,ego=copy.deepcopy(body),actors=[body])

    def test_twenty_hz_samples_keep_time_speed_and_exact_source_endpoints(self):
        source=[self.state(i/30,0) for i in range(31)];frozen=copy.deepcopy(source)
        result=sample_executed_states(source,20)
        np.testing.assert_allclose([s['time_s'] for s in result],np.arange(21)/20)
        np.testing.assert_allclose([s['actors'][0]['position_xyz_m'][0] for s in result],np.arange(21)*.6)
        self.assertEqual(result[2],source[3])
        self.assertEqual(source,frozen)
        self.assertEqual(result[1]['actors'][0]['dimensions_m'],[4.,2.,1.5])

    def test_yaw_crosses_pi_continuously_and_actor_identity_is_preserved(self):
        result=sample_executed_states([self.state(0,179),self.state(.1,-179)],20)
        yaw=Rotation.from_quat(result[1]['actors'][0]['orientation_xyzw']).as_euler('xyz',degrees=True)[2]
        self.assertAlmostEqual(abs(yaw),180.)
        self.assertEqual(result[1]['actors'][0]['actor_id'],'actor')


if __name__=='__main__':unittest.main()
