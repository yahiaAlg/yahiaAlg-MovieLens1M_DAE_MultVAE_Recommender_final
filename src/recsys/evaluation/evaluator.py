"""Full-catalogue ranking shared by every model."""

import numpy as np
import torch
from scipy import sparse

from recsys.data.dataset import ProcessedData
from recsys.evaluation.metrics import ndcg_at_k, recall_at_k


def rank_items(
    scores: np.ndarray, exclude: sparse.csr_matrix, k: int, device: torch.device | str = "cpu"
) -> list[np.ndarray]:
    """Return each row's top-k item indices, never including excluded items.

    Ties are ordered by item index (stable sort) so that results are repeatable.
    Sorting happens on `device`, which is much faster on a GPU.
    """
    ranked = torch.tensor(np.asarray(scores), device=device)
    if not ranked.is_floating_point():
        ranked = ranked.double()
    if not torch.isfinite(ranked).all():
        raise ValueError("The model produced NaN or infinite scores")
    rows, columns = (torch.as_tensor(a.astype(np.int64), device=device) for a in exclude.nonzero())
    ranked[rows, columns] = -torch.inf
    values, order = torch.sort(ranked, dim=1, descending=True, stable=True)
    keep = torch.isfinite(values[:, :k]).cpu().numpy()
    return [row[mask] for row, mask in zip(order[:, :k].cpu().numpy(), keep)]


def split_views(data: ProcessedData, split: str) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Return (targets, excluded items) for 'validation' or 'test'."""
    if split == "validation":
        return data.validation, data.train
    if split == "test":
        return data.test, data.train + data.validation
    raise ValueError("split must be 'validation' or 'test'")


def evaluate(
    model, data: ProcessedData, split: str, k_values: list[int], batch_size: int = 500,
    device: torch.device | str | None = None,
) -> dict[str, float]:
    """Average Recall@K and nDCG@K over users that have a target in the split.

    `model.score(user_indices, history)` receives training history only.
    `device` is where ranking runs; by default the device of the model's weights.
    """
    if device is None:
        device = next(model.parameters()).device if hasattr(model, "parameters") else "cpu"
    targets, exclude = split_views(data, split)
    users = np.flatnonzero(np.diff(targets.indptr))
    totals = {f"{name}@{k}": 0.0 for name in ("recall", "ndcg") for k in k_values}
    for start in range(0, len(users), batch_size):
        batch = users[start : start + batch_size]
        scores = model.score(batch, data.train[batch])
        ranked = rank_items(scores, exclude[batch], max(k_values), device)
        for user, items in zip(batch, ranked):
            relevant = targets.indices[targets.indptr[user] : targets.indptr[user + 1]].tolist()
            items = items.tolist()
            for k in k_values:
                totals[f"recall@{k}"] += recall_at_k(items, relevant, k)
                totals[f"ndcg@{k}"] += ndcg_at_k(items, relevant, k)
    return {name: total / len(users) for name, total in totals.items()}
