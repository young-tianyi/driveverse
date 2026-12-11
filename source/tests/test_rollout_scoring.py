from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from closed_loop.commands.score_run import main as score_run
from closed_loop.evaluation.paper_scores import rollout_scores
from closed_loop.evaluation.rollout_scoring import PROTOCOL, score_rollout


def episode(times, *, progress, speed, duration=3.):
    return {
        'config': {'duration_s': duration, 'sample_id': 'fixture'},
        'records': [dict(time_s=t, ego=dict(route_s_m=progress(t), heading_xy=[1., 0.],
                                           position_xy_m=[progress(t), 0.], speed_mps=speed(t))) for t in times],
    }


class RolloutScoringTests(unittest.TestCase):
    def setUp(self):
        self.ids = dict(case_id='case', policy_id='policy')
        self.times = [n / 20 for n in range(61)]
        # Reference ends between the policy's samples.
        self.reference = episode([0., 1., 2.34], progress=lambda t: 4*t, speed=lambda t: 4.)
        self.binding = dict(protocol=PROTOCOL, duration_s=3., minimum_progress_m=2., witness_progress_m=9.36)
        self.result = dict(status='completed', collision=False, contacts=[], success=True,
                           policy_receipts=[{'time_s': .5}], warm_handoff={'time_s': 1.})

    def test_overlap_uses_same_timestamps_and_handoff_excludes_warmup(self):
        run = episode(self.times, progress=lambda t: 2*t, speed=lambda t: 2.)
        row = score_rollout(run, self.result, self.reference, self.binding, **self.ids)
        self.assertEqual((row['start_s'], row['end_s']), (1., 2.34))
        self.assertAlmostEqual(row['reference_progress_m'], 5.36)
        self.assertAlmostEqual(row['scoring']['controlled_progress_m'], 4.)
        self.assertEqual(row['scoring']['comfort_segments'], 2)
        self.assertTrue(row['success'])
        self.assertAlmostEqual(rollout_scores(row)['efficiency'], .5)
        # Ten meters before takeover cannot compensate for one meter after it.
        stopped = episode(self.times, progress=lambda t: 10*min(t, 1.) + .5*max(0., t-1.),
                          speed=lambda t: 10. if t < 1. else .5)
        stopped['final_info'] = {'collision': True}  # Peer contact does not contribute to CR.
        row = score_rollout(stopped, self.result, self.reference, self.binding, **self.ids)
        self.assertFalse(row['success'])
        self.assertFalse(row['collision'])
        self.assertEqual(rollout_scores(row)['overall'], 0.)

    def test_early_contact_uses_preceding_motion_segment_and_no_unearned_quality(self):
        run = episode(self.times[:3], progress=lambda t: 4*t, speed=lambda t: 4.)
        result = dict(status='completed', contacts=[{'actor_id': 'other', 'time_s': .05}],
                      collision=True, policy_receipts=[])
        impact = dict(actor_id='other', contact_s=.05, records=[
            {'time_s': 0., 'actor_position_xy_m': [1., 0.]},
            {'time_s': .05, 'actor_position_xy_m': [1., .15]},
        ])
        row = score_rollout(run, result, self.reference, self.binding, impact_evidence=impact, **self.ids)
        self.assertAlmostEqual(row['impact_velocity_mps'], 5.)
        self.assertIsNone(row['comfort'])
        self.assertIsNone(rollout_scores(row)['efficiency'])
        self.assertEqual(row['scoring']['comfort_unavailable_reason'], 'ego_contact_before_policy_takeover')
        with self.assertRaisesRegex(ValueError, 'motion evidence'):
            score_rollout(run, result, self.reference, self.binding, **self.ids)

    def test_comfort_rejects_sustained_above_bound_acceleration(self):
        run = episode(self.times, progress=lambda t: 1.5*t*t, speed=lambda t: 3*t)
        row = score_rollout(run, self.result, self.reference, self.binding, **self.ids)
        self.assertTrue(row['success'])
        self.assertEqual(row['comfort'], 0.)

    def test_public_entry_point_checks_reference_and_emits_a_jsonl_row(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            refdir = root/'references'/'case'
            refdir.mkdir(parents=True)
            data = json.dumps(self.reference).encode()
            (refdir/'episode.json').write_bytes(data)
            sha = sha256(data).hexdigest()
            manifest = dict(schema_version='driveverse.reference.v1', case_id='case', episode='episode.json',
                            episode_sha256=sha, paper_efficiency_binding='verified',
                            paper_scoring=dict(self.binding, source_episode_sha256=sha))
            (refdir/'reference.json').write_text(json.dumps(manifest), encoding='utf-8')
            run = episode(self.times, progress=lambda t: 2*t, speed=lambda t: 2.)
            run.update(schema_version='driveverse.scoring-input.v1', episode_id='run', case_id='case')
            capture = json.dumps(run).encode()
            (root/'scoring_input.json').write_bytes(capture)
            result = dict(self.result, purpose='policy_evaluation', generated=True, episode_id='run',
                          scoring_input_sha256=sha256(capture).hexdigest())
            path = root/'result.json'
            path.write_text(json.dumps(result), encoding='utf-8')
            out = root/'scores.jsonl'
            argv = ['--run-dir', str(root), '--data-root', str(root), '--policy-id', 'policy', '--out', str(out)]
            score_run(argv)
            scored, = out.read_text(encoding='utf-8').splitlines()
            self.assertTrue(json.loads(scored)['success'])
            self.assertEqual(json.loads(scored)['scoring']['reference_episode_sha256'], sha)
            with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit):
                score_run([*argv, '--run-dir', str(root)])
            self.assertIn('more than one evaluation for case', stderr.getvalue())
            self.assertEqual(out.read_text(encoding='utf-8'), scored + '\n')
            path.write_text(json.dumps(dict(result, diagnostic=True)), encoding='utf-8')
            with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit):
                score_run(argv)
            self.assertIn('geometry and smoke runs are diagnostics', stderr.getvalue())
