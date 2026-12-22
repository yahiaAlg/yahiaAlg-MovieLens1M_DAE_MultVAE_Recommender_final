"""CLI: compare popularity, Item-kNN and any trained checkpoints."""

import argparse
import sys
import time

import pandas as pd
import yaml

from recsys.config import load_config
from recsys.data.dataset import load_processed
from recsys.evaluation.evaluator import evaluate
from recsys.models.itemknn import ItemKNN
from recsys.models.popularity import Popularity
from recsys.training.checkpoint import load_model
from recsys.training.trainer import new_run_dir


def main() -> int:
    """Evaluate all available models on one split and save the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--processed-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--checkpoint", nargs="+", default=[],
                        help="one or more trained models (best.pt)")
    parser.add_argument("--split", choices=["validation", "test"], default="validation",
                        help="use 'test' only once, after all settings are frozen")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        data = load_processed(args.processed_dir or config["data"]["processed_dir"])
        run_dir = new_run_dir(args.output_dir or config["outputs"]["root_dir"], "evaluate")
        neighbors = config["itemknn"]["neighbors"]
        builders = {
            "popularity (sanity)": lambda: Popularity().fit(data.train),
            f"item-knn (k={neighbors})": lambda: ItemKNN(neighbors).fit(data.train),
        }
        for path in args.checkpoint:
            builders[path] = lambda path=path: load_model(path, data)
        rows = []
        for name, build in builders.items():
            started = time.perf_counter()
            model = build()
            built = time.perf_counter()
            metrics = evaluate(model, data, args.split, config["evaluation"]["k_values"])
            rows.append(
                {"model": getattr(model, "name", name), "split": args.split,
                 "dataset": config["data"]["dataset"],
                 "seed": config["project"]["seed"], **metrics,
                 "fit_or_load_seconds": built - started,
                 "evaluation_seconds": time.perf_counter() - built,
                 "checkpoint": name if name in args.checkpoint else ""}
            )
        table = pd.DataFrame(rows)
        table.to_csv(run_dir / f"metrics_{args.split}.csv", index=False)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(table.to_string(index=False, float_format="%.4f"))
    print(f"Saved to {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
