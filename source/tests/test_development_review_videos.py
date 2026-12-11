"""The observation audit survives an optional video encoder failure."""
import base64
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from closed_loop.development.development_audit import audit


class ReviewVideoTests(unittest.TestCase):
    def test_next_render_and_video_failure_are_reported_independently(self):
        with tempfile.TemporaryDirectory() as tmp:
            trial = Path(tmp)
            branch = trial/'simwam'
            run = branch/'ws_run'

            def write(path, data):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(data))

            rgb = run/'current.jpg'
            run.mkdir(parents=True)
            self.assertTrue(cv2.imwrite(str(rgb), np.zeros((8, 8, 3), np.uint8)))
            payload = rgb.read_bytes()
            sha = hashlib.sha256(payload).hexdigest()
            control = {'acceleration_mps2': 1.0}
            decision = dict(observation_id='a', time_s=0, image_path=str(rgb),
                raw_policy_trajectory_ego_xy_m=[[0, 0]]*20, execution=dict(time_s=1,
                applied_action_verified=True, applied_action=control))
            write(branch/'policy_process/policy/decisions.json', [decision])
            write(branch/'policy_process/deployment.json', dict(checkpoint='fixture', checkpoint_bytes=1))
            write(branch/'metrics.json', dict(numeric_replay={'verified': True}))
            write(run/'episode.json', dict(records=[{'time_s': 0}, {'time_s': 1}], final_info={'time_s': 1}, episode_id='e'))
            write(run/'agent_trace.json', dict(receipts=[{'execution_receipt': {'applied_action': control}}]))
            write(run/'observations/a.json', dict(observation_id='a', observation_backend={'image_sha256': sha},
                image_jpeg_base64=base64.b64encode(payload).decode()))
            request = run/'world_model/e/generated/b/request.json'
            write(request, dict(executed_action_receipt={'applied_action': control}, conditions=[{'time_s': 1}]))
            frames = [dict(observation_id=k, time_s=t, generated=True, image_path=rgb.name, sha256=sha)
                      for k, t in [('a', 0), ('b', 1)]]
            (run/'world_model/frame_index.jsonl').write_text('\n'.join(map(json.dumps, frames)))
            with patch('closed_loop.development.development_audit.export_review', side_effect=OSError('encoder unavailable')) as encode:
                self.assertEqual(audit(trial)['status'], 'passed')
                encode.assert_not_called()
                report = audit(trial, export=True)
                self.assertEqual(report['status'], 'passed')
                self.assertEqual(report['video_export_status'], 'error')
                self.assertEqual(report, json.loads((trial/'closed_loop_audit.json').read_bytes()))
            write(request, dict(executed_action_receipt={'applied_action': {}}, conditions=[{'time_s': 1}]))
            self.assertIn('decision 0: next WM request used another action', audit(trial)['errors'])
