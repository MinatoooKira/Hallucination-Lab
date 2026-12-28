"""Run the bundled two-state TrpR design or perform a read-only preflight."""
from pathlib import Path
import argparse
import json
import sys

# Support execution by absolute file path from any working directory.
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('example.toml'))
    parser.add_argument('--check', action='store_true', help='Validate inputs and report model readiness without running')
    parser.add_argument('--gradient-only', action='store_true', help='Run the two matched WT backward checks only')
    parser.add_argument('--output', type=Path, help='New output directory, never overwritten')
    args = parser.parse_args()
    from examples.trpr.workflow import check, inputs, run
    if args.check:
        print(json.dumps(check(args.config), default=str, indent=2))
        return
    if args.output is None:
        from hallucination_lab.api.task import destination
        config, _, _ = inputs(args.config)
        args.output = destination(config['name'], None, False)[0]
    print(run(args.output, args.config, args.gradient_only))


if __name__ == '__main__':
    main()
