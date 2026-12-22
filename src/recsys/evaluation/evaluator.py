"""Full-catalogue ranking shared by every model."""

import numpy as np
from scipy import sparse

from recsys.data.dataset import ProcessedData
from recsys.evaluation.metrics import ndcg_at_k, recall_at_k


def rank_items(scores: np.ndarray, exclude: sparse.csr_matrix, k: int) -> list[np.ndarray]:
    """Return each row's top-k item indices, never including excluded items.

    Ties are ordered by item index so that results are repeatable.
    """
    scores = np.array(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("The model produced NaN or infinite scores")
    rows, columns = exclude.nonzero()
    scores[rows, columns] = -np.inf
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return [row[np.isfinite(scores[i, row])] for i, row in enumerate(order)]


def split_views(data: ProcessedData, split: str) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Return (targets, excluded items) for 'validation' or 'test'."""
    if split == "validation":
        return data.validation, data.train
    if split == "test":
        return data.test, data.train + data.validation
    raise ValueError("split must be 'validation' or 'test'")


def evaluate(
    model, data: ProcessedData, split: str, k_values: list[int], batch_size: int = 500
) -> dict[str, float]:
    """Average Recall@K and nDCG@K over users that have a target in the split.

    `model.score(user_indices, history)` receives training history only.
    """
    targets, exclude = split_views(data, split)
    users = np.flatnonzero(np.diff(targets.indptr))
    totals = {f"{name}@{k}": 0.0 for name in ("recall", "ndcg") for k in k_values}
    for start in range(0, len(users), batch_size):
        batch = users[start : start + batch_size]
        scores = model.score(batch, data.train[batch])
        ranked = rank_items(scores, exclude[batch], max(k_values))
        for user, items in zip(batch, ranked):
            relevant = targets.indices[targets.indptr[user] : targets.indptr[user + 1]].tolist()
            items = items.tolist()
            for k in k_values:
                totals[f"recall@{k}"] += recall_at_k(items, relevant, k)
                totals[f"ndcg@{k}"] += ndcg_at_k(items, relevant, k)
    return {name: total / len(users) for name, total in totals.items()}
