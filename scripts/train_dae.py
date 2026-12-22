"""CLI: train the denoising autoencoder."""

import argparse
import json
import sys

from recsys.config import load_config
from recsys.data.dataset import load_processed
from recsys.training.trainer import train_dae


def main() -> int:
    """Parse arguments and train."""
    parser = argparse.ArgumentParser(description=__doc__)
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
            ("dae", "device", args.device),
            ("dae", "epochs", args.epochs),
            ("project", "seed", args.seed),
        ]
        for section, key, value in overrides:
            if value is not None:
                config[section][key] = value
        result = train_dae(load_processed(config["data"]["processed_dir"]), config)
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
