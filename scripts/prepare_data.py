"""CLI: build the frozen train/validation/test matrices."""

import argparse
import json
import sys

from recsys.config import load_config
from recsys.data.dataset import prepare_dataset

OVERRIDES = {
    "dataset": "dataset",
    "raw_dir": "raw_dir",
    "processed_dir": "processed_dir",
    "threshold": "positive_rating_threshold",
}


def main() -> int:
    """Parse arguments, apply overrides and run the pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset", choices=["ml-1m", "ml-10m"])
    parser.add_argument("--raw-dir")
    parser.add_argument("--processed-dir")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--min-interactions", type=int, help="sets both user and item minimum")
    parser.add_argument("--force", action="store_true", help="replace existing processed data")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        for argument, key in OVERRIDES.items():
            if getattr(args, argument) is not None:
                config["data"][key] = getattr(args, argument)
        if args.min_interactions is not None:
            config["data"]["min_user_interactions"] = args.min_interactions
            config["data"]["min_item_interactions"] = args.min_interactions
        summary = prepare_dataset(config, args.force)
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
