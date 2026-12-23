"""Checkpoint 2 demo: BPR-MF (baseline) and DAE (advanced) for the same user.

Run from the repository root after scripts/prepare_data.py.
"""

import argparse
import sys

import numpy as np

from recsys.data.dataset import ProcessedData, load_processed
from recsys.evaluation.evaluator import rank_items
from recsys.recommendation.recommend import recommend_for_user
from recsys.training.checkpoint import load_model

CHECKPOINTS = {
    "BPR-MF (baseline)": "outputs/runs/bpr_mf-20261222-232717-814210/best.pt",
    "DAE (advanced)": "outputs/runs/dae-20261222-232831-803892/best.pt",
}


def title_of(data: ProcessedData, item: int) -> str:
    """Return the title of the movie at matrix column `item`."""
    titles = data.movies.set_index("item_id")["title"]
    return titles.get(int(data.item_ids[item]), "unknown")


def validation_rank(model, data: ProcessedData, user: np.ndarray) -> int | None:
    """Return where the user's held-out validation movie is ranked (1 = first)."""
    target = data.validation[user].indices
    if not len(target):
        return None
    scores = model.score(user, data.train[user])
    order = rank_items(scores, data.train[user], len(data.item_ids))[0]
    return int(np.flatnonzero(order == target[0])[0]) + 1


def main() -> int:
    """Print the user's history sample, both top-10 lists and the validation rank."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--user-id", type=int, default=1)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    try:
        data = load_processed(args.processed_dir)
        matches = np.flatnonzero(data.user_ids == args.user_id)
        if not len(matches):
            raise ValueError(f"User {args.user_id} is not in the processed data")
        user = matches
        liked = data.train[user].indices
        print(f"User {args.user_id}: {len(liked)} liked movies in training. A sample:")
        for item in liked[:8]:
            print(f"  - {title_of(data, item)}")
        for label, path in CHECKPOINTS.items():
            model = load_model(path, data)
            print(f"\n{label}: top {args.k}")
            for rank, row in enumerate(recommend_for_user(model, args.user_id, data, args.k), 1):
                print(f"  {rank:2d}. {row['title']}")
            position = validation_rank(model, data, user)
            if position is not None:
                held_out = title_of(data, data.validation[user].indices[0])
                print(f"  Held-out movie '{held_out}' is ranked {position} of {len(data.item_ids)}.")
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
