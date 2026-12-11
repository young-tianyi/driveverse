"""Aggregate a complete case × policy matrix using the Table 1 formulas."""

import argparse
import json
from pathlib import Path

from closed_loop.evaluation.benchmark_data import final90_cases
from closed_loop.evaluation.paper_scores import aggregate


def main(argv=None):
    parser = argparse.ArgumentParser(prog='driveverse score', description=__doc__)
    cohort = parser.add_mutually_exclusive_group(required=True)
    cohort.add_argument('--index', type=Path, help='explicit case and policy matrix')
    cohort.add_argument('--final90', action='store_true', help='use the fixed paper case IDs')
    parser.add_argument('--policy-id', action='append', help='policy ID to score with --final90; repeat for multiple')
    parser.add_argument('--runs', required=True, nargs='+', type=Path,
                        help='JSONL files or directories containing scored .jsonl files')
    parser.add_argument('--out', type=Path, help='Output JSON file (default: stdout)')
    args = parser.parse_args(argv)
    if args.final90 != bool(args.policy_id):
        parser.error('--final90 requires at least one --policy-id; --index already specifies policy IDs')
    try:
        if args.final90:
            index = dict(schema_version='driveverse.score-index.v1', policy_ids=args.policy_id,
                         case_ids=[row['case_id'] for row in final90_cases()])
        else:
            index = json.loads(args.index.read_text(encoding='utf-8'))
        def rows():
            paths = []
            for item in args.runs:
                files = sorted(item.glob('*.jsonl')) if item.is_dir() else [item]
                if not files:
                    raise ValueError(f'no scored .jsonl files found in {item}')
                paths.extend(files)
            for path in paths:
                with path.open(encoding='utf-8') as lines:
                    for lineno, line in enumerate(lines, 1):
                        if line.strip():
                            try:
                                yield json.loads(line)
                            except ValueError as error:
                                raise ValueError(f'{path}:{lineno}: {error}') from error

        table = aggregate(index, rows())
        report = json.dumps(table, indent=2, allow_nan=False) + '\n'
        if args.out:
            args.out.write_text(report, encoding='utf-8')
        else:
            print(report, end='')
    except (OSError, ValueError) as error:
        parser.error(str(error))
