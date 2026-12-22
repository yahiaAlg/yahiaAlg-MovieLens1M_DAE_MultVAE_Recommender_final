"""Small synthetic files in MovieLens 1M format. For tests only, never for results."""

from pathlib import Path

import numpy as np


def write_synthetic_movielens(
    raw_dir: str | Path, users: int = 60, items: int = 40, seed: int = 0
) -> None:
    """Write ml-1m/ratings.dat and movies.dat where users prefer one item group."""
    rng = np.random.default_rng(seed)
    folder = Path(raw_dir) / "ml-1m"
    folder.mkdir(parents=True, exist_ok=True)
    groups = np.arange(items) % 4
    ratings = []
    for user in range(users):
        weights = np.where(groups == user % 4, 8.0, 1.0)
        chosen = rng.choice(items, size=12, replace=False, p=weights / weights.sum())
        for time, item in enumerate(chosen):
            rating = 5 if groups[item] == user % 4 else int(rng.integers(2, 6))
            ratings.append(f"{user + 1}::{item + 1}::{rating}::{1000 + time}")
    movies = [f"{i + 1}::Movie {i + 1}: Test (2000)::Group{groups[i]}" for i in range(items)]
    (folder / "ratings.dat").write_text("\n".join(ratings) + "\n", encoding="latin-1")
    (folder / "movies.dat").write_text("\n".join(movies) + "\n", encoding="latin-1")
