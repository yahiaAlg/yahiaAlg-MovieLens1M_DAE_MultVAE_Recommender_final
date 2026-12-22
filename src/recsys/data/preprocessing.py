"""Implicit-feedback conversion and k-core filtering."""

import pandas as pd


def build_implicit_feedback(
    ratings: pd.DataFrame, threshold: float = 4.0, mode: str = "binary_threshold"
) -> pd.DataFrame:
    """Keep ratings >= threshold as positive events.

    Returns columns user_id, item_id, value, timestamp with one row per pair.
    `value` is 1 in binary mode and the number of positive events in count mode.
    """
    if mode not in ("binary_threshold", "count"):
        raise ValueError(f"Unknown feedback mode {mode!r}")
    positives = ratings[ratings["rating"] >= threshold]
    result = positives.groupby(["user_id", "item_id"], as_index=False).agg(
        value=("rating", "size"), timestamp=("timestamp", "max")
    )
    if mode == "binary_threshold":
        result["value"] = 1
    return result


def filter_min_interactions(
    interactions: pd.DataFrame, min_user_interactions: int = 5, min_item_interactions: int = 5
) -> tuple[pd.DataFrame, dict]:
    """Iterative k-core: repeat both filters until every user and item qualifies."""
    data = interactions
    report = {"rounds": 0, "removed_by_user_filter": 0, "removed_by_item_filter": 0}
    while True:
        size_before = len(data)
        user_counts = data.groupby("user_id")["item_id"].transform("size")
        data = data[user_counts >= min_user_interactions]
        report["removed_by_user_filter"] += size_before - len(data)
        size_middle = len(data)
        item_counts = data.groupby("item_id")["user_id"].transform("size")
        data = data[item_counts >= min_item_interactions]
        report["removed_by_item_filter"] += size_middle - len(data)
        report["rounds"] += 1
        if len(data) == size_before:
            return data.reset_index(drop=True), report


def describe(interactions: pd.DataFrame) -> dict:
    """Count users, items and interactions, and compute matrix density."""
    users = int(interactions["user_id"].nunique())
    items = int(interactions["item_id"].nunique())
    density = len(interactions) / (users * items) if users and items else 0.0
    return {
        "users": users,
        "items": items,
        "interactions": len(interactions),
        "density": density,
        "sparsity": 1.0 - density,
    }
