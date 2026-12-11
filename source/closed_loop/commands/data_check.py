"""Verify a Final90 data bundle without importing models or starting workers."""

import argparse
import json
from pathlib import Path

from closed_loop.evaluation.benchmark_data import case_path, final90_cases, read_design, read_reference
from closed_loop.evaluation.paper_scores import reference_progress


def inspect_case(root, indexed, *, inputs=False):
    case_id = indexed['case_id']
    plan, design = read_design(root, case_id)
    episode, reference = read_reference(root, case_id)
    if not plan or episode.get('schema_version') != 'interactive.episode.v1':
        raise ValueError('expected a nonempty initial design and a reference episode')
    timeline = reference['timeline']
    records = episode['records']
    if (reference['acceptance'] not in ('archived_harness_pass', 'alternate_harness_pass')
            or reference['development_outcome']['status'] != 'pass'
            or reference['paper_efficiency_binding'] != 'verified'
            or reference['paper_scoring']['source_episode_sha256'] != reference.get('archived_episode_sha256', reference['episode_sha256'])
            or timeline['start_s'] != records[0]['time_s'] or timeline['end_s'] != records[-1]['time_s']
            or abs(reference_progress(episode, timeline['start_s'], timeline['end_s']) - timeline['progress_m']) > 1e-6):
        raise ValueError('reference acceptance, binding or timeline does not match the evidence')
    manifest_file = case_path(root, case_id)
    if inputs:
        from closed_loop.commands.evaluate import check_case, load_case
        from closed_loop.evaluation.multiview import WAYMO_VIEWS

        manifest = load_case(argparse.Namespace(case_manifest=None, case_id=case_id, data_root=root))
        lookup = indexed['source']
        expected = f"waymo:{lookup['segment_id']}:{lookup['frame_index']:06d}"
        if manifest.get('candidate_id') != expected:
            raise ValueError(f'case source does not match the paper index: expected {expected}')
        check_case(manifest, WAYMO_VIEWS, opendwm=True, check_episode=True)
    return dict(case_id=case_id, status='checked', design=design['initial_plan']['status'],
                reference=reference['acceptance'],
                inputs='checked' if inputs else ('present_unchecked' if manifest_file.is_file() else 'not_in_bundle'))


def main(argv=None):
    parser = argparse.ArgumentParser(prog='driveverse data-check', description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--case-id', action='append', help='check this case; repeat or omit to check all 90')
    parser.add_argument('--inputs', action='store_true',
                        help='also require evaluation files and check the scene identity and all five views')
    args = parser.parse_args(argv)
    rows = {row['case_id']: row for row in final90_cases()}
    ids = list(dict.fromkeys(args.case_id or rows))
    unknown = set(ids) - rows.keys()
    if unknown:
        parser.error('unknown Final90 case IDs: ' + ', '.join(sorted(unknown)))
    result = []
    for case_id in ids:
        try:
            result.append(inspect_case(args.data_root, rows[case_id], inputs=args.inputs))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, ImportError) as error:
            result.append(dict(case_id=case_id, status='error', detail=str(error)))
    count = sum(row['status'] == 'checked' for row in result)
    print(json.dumps(dict(checked=count, requested=len(ids), cases=result), indent=2))
    if count != len(ids):
        raise SystemExit(1)
