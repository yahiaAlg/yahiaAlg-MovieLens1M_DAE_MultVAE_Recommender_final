"""Command-line handling shared by the training scripts."""

import argparse
import json
import sys
from collections.abc import Callable

from recsys.config import load_config
from recsys.data.dataset import ProcessedData, load_processed


def run_training(
    section: str, train: Callable[[ProcessedData, dict], dict], description: str
) -> int:
    """Parse the common options, apply them to `config[section]` and train."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--processed-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        overrides = [
            ("data", "processed_dir", args.processed_dir),
            ("outputs", "root_dir", args.output_dir),
            (section, "device", args.device),
            (section, "epochs", args.epochs),
            ("project", "seed", args.seed),
        ]
        for name, key, value in overrides:
            if value is not None:
                config[name][key] = value
        result = train(load_processed(config["data"]["processed_dir"]), config)
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0
