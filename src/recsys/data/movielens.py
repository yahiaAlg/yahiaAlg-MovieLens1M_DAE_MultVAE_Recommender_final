"""Parsers for the '::'-delimited MovieLens 1M and 10M files."""

from pathlib import Path

import pandas as pd

from recsys.data.download import DATASETS

MOVIE_ENCODING = {"ml-1m": "latin-1", "ml-10m": "utf-8"}


def read_ratings(path: Path) -> pd.DataFrame:
    """Read `user::item::rating::timestamp` rows.

    Splitting on a single ':' lets pandas use its fast C parser; the three
    empty columns between the values must then be empty on every row.
    """
    try:
        table = pd.read_csv(path, sep=":", header=None)
    except pd.errors.ParserError as error:
        raise ValueError(f"{path}: malformed rows ({error})") from error
    if table.shape[1] != 7 or not table[[1, 3, 5]].isna().all().all():
        raise ValueError(f"{path}: expected rows of the form user::item::rating::timestamp")
    ratings = table[[0, 2, 4, 6]].copy()
    ratings.columns = ["user_id", "item_id", "rating", "timestamp"]
    if ratings.isna().any().any() or not all(
        pd.api.types.is_numeric_dtype(ratings[column]) for column in ratings
    ):
        raise ValueError(f"{path}: missing or non-numeric values")
    return ratings


def read_movies(path: Path, encoding: str) -> pd.DataFrame:
    """Read `item::title::genres` rows (titles may contain single colons)."""
    rows = []
    with open(path, encoding=encoding) as handle:
        for number, line in enumerate(handle, start=1):
            parts = line.rstrip("\r\n").split("::")
            if len(parts) != 3 or not parts[0].isdigit():
                raise ValueError(f"{path}: malformed line {number}")
            rows.append((int(parts[0]), parts[1], parts[2]))
    return pd.DataFrame(rows, columns=["item_id", "title", "genres"])


def load_movielens(dataset_name: str, raw_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the ratings and movie tables of an extracted MovieLens dataset."""
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset_name!r}")
    folder = Path(raw_dir) / DATASETS[dataset_name][1]
    if not (folder / "ratings.dat").is_file():
        raise FileNotFoundError(f"{folder}/ratings.dat not found; run scripts/download_data.py")
    ratings = read_ratings(folder / "ratings.dat")
    movies = read_movies(folder / "movies.dat", MOVIE_ENCODING[dataset_name])
    return ratings, movies
