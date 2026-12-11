from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from closed_loop.commands import data_check
from closed_loop.evaluation.benchmark_data import final90_cases


class BenchmarkDataTests(unittest.TestCase):
    def test_data_check_accepts_a_verified_witness_and_rejects_modified_design(self):
        case_id = final90_cases()[0]['case_id']
        with TemporaryDirectory() as temp:
            root = Path(temp)
            design = root / 'cases' / case_id / 'design'
            reference = root / 'references' / case_id

            def save(folder, name, value):
                folder.mkdir(parents=True, exist_ok=True)
                raw = json.dumps(value).encode()
                (folder/name).write_bytes(raw)
                return sha256(raw).hexdigest()

            plan_sha = save(design, 'director_plan.json', {'decision': 'generate'})
            save(design, 'design.json', dict(
                schema_version='driveverse.case-design.v1', case_id=case_id,
                initial_plan=dict(status='archived_initial_plan', path='director_plan.json', sha256=plan_sha)))
            ref_sha = save(reference, 'episode.json', dict(
                schema_version='interactive.episode.v1', records=[
                    {'time_s': 0., 'ego': {'route_s_m': 0.}},
                    {'time_s': 1., 'ego': {'route_s_m': 2.}},
                ]))
            save(reference, 'reference.json', dict(
                schema_version='driveverse.reference.v1', case_id=case_id, episode='episode.json',
                episode_sha256=ref_sha, acceptance='alternate_harness_pass',
                development_outcome={'status': 'pass'}, paper_efficiency_binding='verified',
                paper_scoring={'source_episode_sha256': ref_sha},
                timeline=dict(start_s=0., end_s=1., progress_m=2.)))
            argv = ['--data-root', str(root), '--case-id', case_id]
            with redirect_stdout(StringIO()) as stdout:
                data_check.main(argv)
            self.assertEqual(json.loads(stdout.getvalue())['cases'][0]['inputs'], 'not_in_bundle')
            save(design, 'director_plan.json', {'decision': 'skip'})
            with redirect_stdout(StringIO()) as stdout, self.assertRaises(SystemExit) as error:
                data_check.main(argv)
            self.assertEqual(error.exception.code, 1)
            self.assertIn('initial design checksum does not match', json.loads(stdout.getvalue())['cases'][0]['detail'])
