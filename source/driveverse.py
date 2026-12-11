"""Command line entry point for DriveVerse."""

import argparse
from importlib import import_module


COMMANDS = {
    'smoke': ('examples.smoke', 'Run the synthetic CPU closed loops'),
    'design': ('closed_loop.commands.design', 'Design a scenario from a supplied prepared scene'),
    'develop': ('closed_loop.commands.develop', 'Run single-view development and Harness Ego'),
    'cases': ('closed_loop.commands.cases', 'List or inspect the paper benchmark case IDs'),
    'data-check': ('closed_loop.commands.data_check', 'Check the benchmark data bundle on CPU'),
    'evaluate': ('closed_loop.commands.evaluate', 'Evaluate an existing case with pluggable multi-camera backends'),
    'score-run': ('closed_loop.commands.score_run', 'Score saved evaluations against their paired references'),
    'score': ('closed_loop.commands.score', 'Aggregate scored benchmark rollouts offline'),
    'reference-progress': ('closed_loop.commands.reference_progress', 'Inspect a saved reference trajectory offline'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest='command', required=True)
    for name, (_, description) in COMMANDS.items():
        subcommands.add_parser(name, help=description, add_help=False)
    args, rest = parser.parse_known_args()
    module, _ = COMMANDS[args.command]
    handler = import_module(module).main
    handler(rest)


if __name__ == '__main__':
    main()
