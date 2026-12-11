"""Compute offline paper scores from saved evaluations and their paired references."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from closed_loop.evaluation.benchmark_data import read_reference
from closed_loop.evaluation.rollout_scoring import score_rollout


def score_directory(run_dir, data_root, policy_id):
    result = json.loads((run_dir/'result.json').read_bytes())
    if result.get('status') != 'completed':
        raise ValueError('run did not complete; log execution errors separately')
    if result.get('purpose') != 'policy_evaluation' or result.get('diagnostic') or not result.get('generated'):
        raise ValueError('score-run requires a generated policy evaluation; geometry and smoke runs are diagnostics')
    raw = (run_dir/'scoring_input.json').read_bytes()
    if sha256(raw).hexdigest() != result.get('scoring_input_sha256'):
        raise ValueError('scoring_input.json checksum does not match the completed result')
    payload = json.loads(raw)
    if (payload.get('schema_version') != 'driveverse.scoring-input.v1'
            or not payload.get('episode_id') or payload['episode_id'] != result.get('episode_id')):
        raise ValueError('scoring_input.json does not match the completed result')
    case_id = payload['case_id']
    reference, manifest = read_reference(data_root, case_id)
    binding = manifest.get('paper_scoring') or {}
    if (manifest.get('paper_efficiency_binding') != 'verified' or
            binding.get('source_episode_sha256') != manifest.get('archived_episode_sha256', manifest['episode_sha256'])):
        raise ValueError(f'{case_id}: reference is not bound to the archived paper scoring protocol')
    row = score_rollout(payload, result, reference, binding, case_id=case_id, policy_id=policy_id,
                        impact_evidence=payload.get('impact_evidence'))
    row['scoring']['reference_episode_sha256'] = manifest['episode_sha256']
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(prog='driveverse score-run', description=__doc__)
    parser.add_argument('--run-dir', action='append', type=Path, required=True,
                        help='completed evaluate output directory; repeat for the same policy')
    parser.add_argument('--data-root', type=Path, required=True, help='benchmark bundle containing references/')
    parser.add_argument('--policy-id', required=True, help='your stable policy/configuration label')
    parser.add_argument('--out', type=Path, help='write JSONL rows to this file (default: stdout)')
    args = parser.parse_args(argv)
    if not args.policy_id.strip():
        parser.error('--policy-id cannot be blank')
    rows = {}
    for path in args.run_dir:
        try:
            row = score_directory(path, args.data_root, args.policy_id)
            case_id = row['case_id']
            if case_id in rows:
                raise ValueError(f'more than one evaluation for {case_id} under this policy ID')
            rows[case_id] = json.dumps(row, allow_nan=False)
        except (OSError, KeyError, TypeError, ValueError, AttributeError, IndexError) as error:
            parser.error(f'{path}: {error}')
    text = '\n'.join(rows.values()) + '\n'
    try:
        if args.out:
            args.out.write_text(text, encoding='utf-8')
        else:
            print(text, end='')
    except OSError as error:
        parser.error(str(error))
