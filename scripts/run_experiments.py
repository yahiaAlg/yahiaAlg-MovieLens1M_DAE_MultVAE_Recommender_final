"""CLI: train all models, run the beta study, then compare and plot them."""

import argparse
import json
import sys

from recsys.config import load_config
from recsys.data.dataset import load_processed
from recsys.experiments import run_experiments


def main() -> int:
    """Parse options and run the suite."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--processed-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int, help="override for a quick trial run")
    parser.add_argument("--split", choices=["validation", "test"], default="validation",
                        help="use 'test' only once, after all settings are frozen")
    parser.add_argument("--reuse", action="store_true",
                        help="use finished runs with the same settings instead of retraining")
    parser.add_argument("--no-beta-study", action="store_true")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.processed_dir:
            config["data"]["processed_dir"] = args.processed_dir
        if args.output_dir:
            config["outputs"]["root_dir"] = args.output_dir
        if args.seed is not None:
            config["project"]["seed"] = args.seed
        for section in ("bpr_mf", "dae", "multvae"):
            if args.device:
                config[section]["device"] = args.device
            if args.epochs is not None:
                config[section]["epochs"] = args.epochs
        data = load_processed(config["data"]["processed_dir"])
        result = run_experiments(
            data, config, args.split, args.reuse, beta_study=not args.no_beta_study
        )
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
