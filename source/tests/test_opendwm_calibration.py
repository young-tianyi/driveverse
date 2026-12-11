"""Integration check for the RGB/calibration contract, using OpenDWM's loader."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image


@unittest.skipUnless(importlib.util.find_spec('dwm'), 'requires the OpenDWM environment')
class OpenDWMCalibrationTests(unittest.TestCase):
    def test_camera_embedding_uses_the_reference_rgb_pixel_coordinates(self):
        import dwm.common
        import torch
        from dwm.pipelines.ctsd import CrossviewTemporalSD
        from closed_loop.model_adapters.opendwm_conditions import prepare

        if not os.environ.get('DRIVEVERSE_OPENDWM_ROOT'):
            self.skipTest('set DRIVEVERSE_OPENDWM_ROOT to an OpenDWM installation')
        model_root = Path(os.environ['DRIVEVERSE_OPENDWM_ROOT'])
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            calibration = {}
            for name, size, intrinsic in [
                ('CAM_FRONT', (1920, 1280), [[2044., 0., 966.], [0., 2044., 624.], [0., 0., 1.]]),
                ('CAM_FRONT_LEFT', (1024, 768), [[800., 0., 512.], [0., 810., 384.], [0., 0., 1.]]),
            ]:
                rgb = out / (name + '.png')
                Image.new('RGB', size).save(rgb)
                calibration[name] = dict(intrin=intrinsic, native_size=list(size),
                    extrin=np.eye(4).tolist(), rgb=str(rgb))
            state = dict(time_s=0., ego=dict(position_xyz_m=[0., 0., 0.],
                orientation_xyzw=[0., 0., 0., 1.]), actors=[])
            data = dict(camera_profile=dict(camera_order=list(calibration),
                calibration=calibration, crossview_mask=[[1, 1], [1, 1]]),
                states=[state], geometry=[], description='A road.',
                case_id='calibration', candidate_id='calibration',
                source_episode='fixture', source_sha256='fixture')
            cfg, _ = prepare(data, out, model_root)
            dataset = dwm.common.create_instance_from_config(cfg['validation_dataset'])
            batch = next(iter(torch.utils.data.DataLoader(dataset,
                **dwm.common.instantiate_config(cfg['preview_dataloader']))))
            metadata = json.loads((out / 'conditions/data.json').read_text())
            camera_ids = CrossviewTemporalSD.get_camera_transform_ids(
                batch, cfg['pipeline']['common_config'])
            for i, (name, camera) in enumerate(calibration.items()):
                np.testing.assert_allclose(metadata['0']['camera_infos'][name]['intrin'], camera['intrin'])
                width, height = camera['native_size']
                self.assertEqual(batch['image_size'][0, 0, i].tolist(), [height, width])
                # Official camera embedding order is fx/W, fy/W, cx/H, cy/W.
                k = camera['intrin']
                expected = [k[0][0]/width, k[1][1]/width, k[0][2]/height, k[1][2]/width]
                np.testing.assert_allclose(camera_ids[0, 0, i, :4].numpy(), expected, rtol=1e-6)
            self.assertEqual(tuple(batch['vae_images'].shape[-2:]), (256, 448))
            self.assertEqual(tuple(batch['3dbox_images'].shape[-2:]), (256, 448))


if __name__ == '__main__':
    unittest.main()
