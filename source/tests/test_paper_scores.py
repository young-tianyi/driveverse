import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from closed_loop.evaluation.benchmark_data import read_reference
from closed_loop.evaluation.paper_scores import aggregate, reference_progress


FIXTURE = Path(__file__).resolve().parents[1]/'examples/fixtures/scoring'


class PaperScoresTests(unittest.TestCase):
    def setUp(self):
        self.index = json.loads((FIXTURE/'index.json').read_text(encoding='utf-8'))
        self.rows = [json.loads(line) for line in (FIXTURE/'runs.jsonl').read_text(encoding='utf-8').splitlines()]

    def test_scores_separate_contact_progress_and_quality(self):
        policy, = aggregate(self.index, self.rows)['policies']
        self.assertAlmostEqual(policy['SR'], 100/3)
        self.assertAlmostEqual(policy['CR'], 100/3)
        self.assertAlmostEqual(policy['IV'], 10)
        self.assertAlmostEqual(policy['C'], 70)
        self.assertAlmostEqual(policy['E'], 100*1.1/3)
        self.assertAlmostEqual(policy['OS'], 100*.85/3)
        self.assertEqual(policy['available'], {'IV': 1, 'C': 3, 'E': 3})

    def test_missing_errored_and_duplicate_runs_do_not_become_driving_failures(self):
        with self.assertRaisesRegex(ValueError, '1 missing'):
            aggregate(self.index, self.rows[:2])
        failed = dict(self.rows[2], status='renderer_error')
        with self.assertRaisesRegex(ValueError, '1 not completed'):
            aggregate(self.index, [*self.rows[:2], failed])
        with self.assertRaisesRegex(ValueError, 'duplicate rollout'):
            aggregate(self.index, [*self.rows, self.rows[0]])

    def test_reference_uses_same_interval_and_does_not_extrapolate(self):
        trace = {'schema_version': 'interactive.episode.v1',
                 'records': [dict(time_s=t, ego={'route_s_m': s}) for t, s in ((0, 20), (1, 22), (2, 28))]}
        self.assertEqual(reference_progress(trace, 1, 2), 6.)
        self.assertEqual(reference_progress(trace, 1, 1.5, interpolate=True), 3.)
        with self.assertRaisesRegex(ValueError, 'between recorded samples'):
            reference_progress(trace, 1, 1.5)
        with self.assertRaisesRegex(ValueError, 'outside the recorded reference horizon'):
            reference_progress(trace, 0, 2.1, interpolate=True)

        with TemporaryDirectory() as temp:
            path = Path(temp)/'references'/'trial'
            path.mkdir(parents=True)
            payload = json.dumps(trace).encode()
            (path/'episode.json').write_bytes(payload)
            (path/'reference.json').write_text(json.dumps(dict(
                schema_version='driveverse.reference.v1', case_id='trial',
                episode='episode.json', episode_sha256=sha256(payload).hexdigest())), encoding='utf-8')
            saved, _ = read_reference(Path(temp), 'trial')
            self.assertEqual(reference_progress(saved, 1, 2), 6.)
            (path/'episode.json').write_bytes(payload + b'\n')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                read_reference(Path(temp), 'trial')
