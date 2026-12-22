"""Build, save and load the frozen sparse dataset shared by all models."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from recsys.data.movielens import load_movielens
from recsys.data.preprocessing import build_implicit_feedback, describe, filter_min_interactions
from recsys.data.splitting import leave_one_out_split

SPLITS = ("train", "validation", "test")


@dataclass
class ProcessedData:
    """Split matrices (users x items) and the index-to-ID mappings."""

    train: sparse.csr_matrix
    validation: sparse.csr_matrix
    test: sparse.csr_matrix
    user_ids: np.ndarray  # user_ids[index] is the MovieLens user ID
    item_ids: np.ndarray  # item_ids[index] is the MovieLens movie ID
    movies: pd.DataFrame


def to_matrix(
    frame: pd.DataFrame, user_ids: np.ndarray, item_ids: np.ndarray
) -> sparse.csr_matrix:
    """Turn (user_id, item_id, value) rows into a sparse users x items matrix."""
    rows = np.searchsorted(user_ids, frame["user_id"].to_numpy())
    columns = np.searchsorted(item_ids, frame["item_id"].to_numpy())
    values = frame["value"].to_numpy(dtype=np.float32)
    return sparse.csr_matrix((values, (rows, columns)), shape=(len(user_ids), len(item_ids)))


def prepare_dataset(config: dict, force: bool = False) -> dict:
    """Run the whole pipeline, write the processed files and return the summary."""
    settings = config["data"]
    output = Path(settings["processed_dir"])
    if (output / "summary.json").exists() and not force:
        raise FileExistsError(f"{output} already holds processed data; use --force to replace it")

    ratings, movies = load_movielens(settings["dataset"], settings["raw_dir"])
    positives = build_implicit_feedback(
        ratings, settings["positive_rating_threshold"], settings["feedback_mode"]
    )
    filtered, report = filter_min_interactions(
        positives, settings["min_user_interactions"], settings["min_item_interactions"]
    )
    train, validation, test, excluded = leave_one_out_split(filtered)
    if train.empty:
        raise ValueError("No data left after filtering; lower the minimum-interaction settings")

    user_ids = np.sort(train["user_id"].unique())
    item_ids = np.sort(filtered["item_id"].unique())
    matrices = [to_matrix(frame, user_ids, item_ids) for frame in (train, validation, test)]

    output.mkdir(parents=True, exist_ok=True)
    for name, matrix in zip(SPLITS, matrices):
        sparse.save_npz(output / f"{name}.npz", matrix)
    mappings = {"user_ids": user_ids.tolist(), "item_ids": item_ids.tolist()}
    (output / "mappings.json").write_text(json.dumps(mappings), encoding="utf-8")
    movies.to_csv(output / "movies.csv", index=False)

    summary = {
        "settings": settings,
        "raw_ratings": len(ratings),
        "positives_after_threshold": len(positives),
        "before_filtering": describe(positives),
        "after_filtering": describe(filtered),
        "filter_report": report,
        "users_excluded_by_split": excluded,
        "split_sizes": {name: int(m.nnz) for name, m in zip(SPLITS, matrices)},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_processed(directory: str | Path) -> ProcessedData:
    """Load the files written by `prepare_dataset`."""
    folder = Path(directory)
    if not (folder / "summary.json").is_file():
        raise FileNotFoundError(f"No processed data in {folder}; run scripts/prepare_data.py")
    matrices = {name: sparse.load_npz(folder / f"{name}.npz") for name in SPLITS}
    mappings = json.loads((folder / "mappings.json").read_text(encoding="utf-8"))
    return ProcessedData(
        **matrices,
        user_ids=np.array(mappings["user_ids"]),
        item_ids=np.array(mappings["item_ids"]),
        movies=pd.read_csv(folder / "movies.csv"),
    )
