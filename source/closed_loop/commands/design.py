"""Generate an independent Director plan from a supplied prepared scene."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

def main(argv=None):
    parser = argparse.ArgumentParser(prog='driveverse design', description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Prepared record.json or scenario directory')
    parser.add_argument('--out', type=Path, help='New design episode directory (required for generation)')
    parser.add_argument('--check', action='store_true', help='verify the scene and build Director context without inference')
    parser.add_argument('--model', default='gpt-6-astra')
    parser.add_argument('--config-prefix', default='DRIVING')
    args = parser.parse_args(argv)
    if not args.source.exists():
        parser.error(f'scene input does not exist: {args.source}')
    from closed_loop.director.ws_adversarial import design_from_first_frame, initial_context

    if args.check:
        if args.out:
            parser.error('--check uses a temporary directory; omit --out')
        try:
            with TemporaryDirectory(prefix='driveverse-design-') as scratch:
                _, context, image = initial_context(args.source, Path(scratch) / 'context', 'hard')
                if not image.is_file() or not image.stat().st_size:
                    raise ValueError(f'initial RGB is missing or empty: {image}')
            options = context['nearby_vehicles'] + context.get('optional_added_participants', [])
            print(json.dumps(dict(status='checked', candidate_id=context['candidate_id'],
                                  duration_s=context['duration_s'],
                                  selectable_actors=sum(bool(a.get('selectable')) for a in options)), indent=2))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as error:
            parser.error(f'{args.source}: {error}')
        return
    if not args.out:
        parser.error('--out is required for generation')
    if args.out.exists():
        parser.error(f'design output already exists: {args.out}')
    from closed_loop.director.recommendation import RecommendationSkipped

    try:
        design_from_first_frame(args.source, args.out, model=args.model, config_prefix=args.config_prefix)
    except RecommendationSkipped as exc:
        parser.exit(1, f'Director skipped the supplied scene: {exc}\n')


if __name__ == '__main__':
    main()
