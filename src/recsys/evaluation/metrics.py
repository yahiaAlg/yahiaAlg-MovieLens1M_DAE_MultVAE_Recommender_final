"""Recall@K and binary-relevance nDCG@K for one user."""

from collections.abc import Collection, Sequence

import numpy as np


def _check(relevant_items: Collection, k: int) -> set:
    """Validate the inputs and return the relevant items as a set."""
    if k < 1:
        raise ValueError("k must be at least 1")
    relevant = set(relevant_items)
    if not relevant:
        raise ValueError("A user without relevant items cannot be scored")
    return relevant


def recall_at_k(recommendations: Sequence, relevant_items: Collection, k: int) -> float:
    """Share of the relevant items that appear in the top k."""
    relevant = _check(relevant_items, k)
    return len(relevant.intersection(recommendations[:k])) / len(relevant)


def ndcg_at_k(recommendations: Sequence, relevant_items: Collection, k: int) -> float:
    """DCG of the top k divided by the best achievable DCG."""
    relevant = _check(relevant_items, k)
    dcg = sum(
        1.0 / np.log2(rank + 1)
        for rank, item in enumerate(recommendations[:k], start=1)
        if item in relevant
    )
    ideal = sum(1.0 / np.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return float(dcg / ideal)
