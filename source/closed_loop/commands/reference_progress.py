"""Read same-interval route progress from a saved reference episode."""

import argparse
import json
from pathlib import Path

from closed_loop.evaluation.benchmark_data import read_reference
from closed_loop.evaluation.paper_scores import reference_progress


def main(argv=None):
    parser = argparse.ArgumentParser(prog='driveverse reference-progress', description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--episode', type=Path)
    source.add_argument('--case-id', help='reference case in --data-root')
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--start-s', required=True, type=float)
    parser.add_argument('--end-s', required=True, type=float)
    parser.add_argument('--interpolate', action='store_true', help='diagnostic linear estimate between saved samples')
    args = parser.parse_args(argv)
    if bool(args.case_id) != bool(args.data_root):
        parser.error('--case-id and --data-root must be used together')
    try:
        details = {}
        if args.case_id:
            episode, manifest = read_reference(args.data_root, args.case_id)
            details = dict(case_id=args.case_id, episode_sha256=manifest['episode_sha256'],
                           acceptance=manifest.get('acceptance', 'unverified'),
                           paper_efficiency_binding=manifest.get('paper_efficiency_binding', 'unverified'))
        else:
            episode = json.loads(args.episode.read_text(encoding='utf-8'))
        value = reference_progress(episode, args.start_s, args.end_s, interpolate=args.interpolate)
        print(json.dumps(dict(start_s=args.start_s, end_s=args.end_s, reference_progress_m=value,
                              alignment='linear_between_samples' if args.interpolate else 'exact_saved_timestamps',
                              **details)))
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        parser.error(str(error))
