"""List the ordered paper cases or inspect one source segment and frame."""

import argparse
import json
from pathlib import Path

from closed_loop.evaluation.benchmark_data import case_path, final90_cases, read_design, read_reference


def main(argv=None):
    parser = argparse.ArgumentParser(prog='driveverse cases', description=__doc__)
    parser.add_argument('--case-id', help='show one case')
    parser.add_argument('--event', action='append', default=[], metavar='TAG',
                        help='require an annotated event tag; repeat to match a combination')
    parser.add_argument('--json', action='store_true', help='list full index rows as JSON')
    parser.add_argument('--data-root', type=Path, help='also inspect the design and reference for --case-id')
    args = parser.parse_args(argv)
    if args.data_root and not args.case_id:
        parser.error('--data-root requires --case-id')
    if args.case_id and args.event:
        parser.error('--event filters the list of cases; omit --case-id')
    rows = [row for row in final90_cases() if set(args.event) <= set(row.get('event_tags', []))]
    if args.case_id:
        row = next((r for r in rows if r['case_id'] == args.case_id), None)
        if row is None:
            parser.error(f'no case in the paper index with ID {args.case_id}')
        if args.data_root:
            try:
                plan, design = read_design(args.data_root, args.case_id)
                _, reference = read_reference(args.data_root, args.case_id)
                row.update(
                    design=dict(design['initial_plan'], title=design['title'],
                                summary=plan.get('director_summary') or plan.get('concept')
                                or plan.get('scene_prompt')),
                    reference={key: reference.get(key) for key in
                               ('acceptance', 'timeline', 'policy', 'actor_protocol', 'paper_efficiency_binding')},
                    local_case_manifest=case_path(args.data_root, args.case_id).is_file(),
                )
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                parser.error(str(error))
        print(json.dumps(row, indent=2))
        return
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print('case_id\twaymo_segment_id\tframe_index')
    for row in rows:
        source = row['source']
        print(f"{row['case_id']}\t{source['segment_id']}\t{source['frame_index']}")
