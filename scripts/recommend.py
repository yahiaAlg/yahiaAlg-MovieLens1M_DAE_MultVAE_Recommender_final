"""CLI: show top-N movies for one user with a trained DAE."""

import argparse
import sys

from recsys.config import load_config
from recsys.data.dataset import load_processed
from recsys.recommendation.recommend import recommend_for_user
from recsys.training.checkpoint import load_dae


def main() -> int:
    """Load the model and print recommendations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--processed-dir")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--user-id", type=int, required=True)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        data = load_processed(args.processed_dir or config["data"]["processed_dir"])
        model = load_dae(args.checkpoint, data.item_ids)
        results = recommend_for_user(model, args.user_id, data, args.k)
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    for rank, row in enumerate(results, start=1):
        print(f"{rank:2d}. {row['title']}  (movie {row['item_id']}, score {row['score']:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
