"""Check the 4 Hz policy clock against real executed conditions and video time."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from closed_loop.runtime.config import ROOT, load_config
from closed_loop.simulation.environment import GeneratedDrivingEnv
from closed_loop.model_adapters.flashdreams_omnidream import aligned_conditions
from closed_loop.rendering.scenario_preview import resample_video_frames
from closed_loop.simulation.timing import configure_generation


class DecisionTimingTests(unittest.TestCase):
    def test_quarter_second_steps_receive_current_executed_conditions(self):
        cfg=load_config(ROOT/'configs/closed_loop_smoke.json')
        configure_generation(cfg)
        # Explicit compatibility test for the later 4 Hz adapter; generation
        # defaults are restored to the observed-good 8/30 second clock.
        cfg['scenario'].update(dt_s=.25,physics_dt_s=1/60)
        cfg['scenario'].update(duration_s=1.,initial_speed_mps=0.)
        cfg['world_model'].update(width_px=160,height_px=96)
        with tempfile.TemporaryDirectory() as tmp:
            env=GeneratedDrivingEnv(cfg['scenario'],cfg['world_model'],Path(tmp))
            try:
                env.reset()
                previous=0.;all_times=[0.]
                for step in range(4):
                    env.step(dict(schema_version='driving.action.v1',observation_id=env.observation_id,
                        valid_for_s=.25,acceleration_mps2=0.,lateral_speed_mps=0.))
                    request=json.loads((env.episode_dir/'generated'/env.observation_id/'request.json').read_text())
                    conditions,padding=aligned_conditions(request,previous,8,30)
                    times=[item['time_s'] for item in conditions]
                    expected=[previous+i/30 for i in range(1,8)]+[(step+1)*.25]
                    np.testing.assert_allclose(times,expected,atol=1e-8,rtol=0)
                    self.assertIsNone(padding)
                    self.assertAlmostEqual(request['time_s'],(step+1)*.25)
                    self.assertLessEqual(max(times),request['time_s'])
                    all_times.extend(times);previous=request['time_s']
                self.assertTrue(env.done)
                self.assertEqual(env.calls,5)
                sampled=resample_video_frames([(t,t) for t in all_times],1.)
                self.assertEqual(len(sampled),30)
                self.assertTrue(all(t<=i/30+1e-8 for i,(t,_) in enumerate(sampled)))
            finally:env.close()

    def test_restored_clock_has_eight_uniform_native_frames_in_every_full_block(self):
        from closed_loop.simulation.timing import ACTOR_PERIOD_S,DIRECTOR_PERIOD_S
        cfg=load_config(ROOT/'configs/closed_loop_smoke.json');configure_generation(cfg)
        dt=8/30
        self.assertEqual(cfg['scenario']['dt_s'],dt)
        self.assertEqual(cfg['scenario']['physics_dt_s'],1/30)
        self.assertEqual(cfg['world_model']['history_frames'],16)
        self.assertEqual(ACTOR_PERIOD_S,4*dt)
        self.assertEqual(DIRECTOR_PERIOD_S,6*dt)
        cfg['scenario'].update(duration_s=3*dt,initial_speed_mps=0.)
        cfg['world_model'].update(width_px=160,height_px=96)
        with tempfile.TemporaryDirectory() as tmp:
            env=GeneratedDrivingEnv(cfg['scenario'],cfg['world_model'],Path(tmp))
            try:
                env.reset();previous=0.
                for step in range(3):
                    env.step(dict(schema_version='driving.action.v1',observation_id=env.observation_id,
                        valid_for_s=dt,acceleration_mps2=0.,lateral_speed_mps=0.))
                    request=json.loads((env.episode_dir/'generated'/env.observation_id/'request.json').read_text())
                    conditions,padding=aligned_conditions(request,previous,8,30)
                    times=[previous]+[c['time_s'] for c in conditions]
                    np.testing.assert_allclose(np.diff(times),[1/30]*8,atol=1e-8,rtol=0)
                    self.assertIsNone(padding)
                    previous=request['time_s']
            finally:env.close()

    def test_video_resampling_preserves_legacy_30fps_and_source_timestamps(self):
        frames=[(i/30,object()) for i in range(301)]
        selected=resample_video_frames(frames,10.)
        self.assertEqual(selected,frames[:-1])
        irregular=[(0.,'initial'),(.23333333,'interior'),(.25,'endpoint'),(.28333333,'next')]
        sampled=resample_video_frames(irregular,.3)
        self.assertEqual(sampled[8],(.25,'endpoint'))


if __name__=='__main__':unittest.main()
