"""Negative sampling for pairwise training."""

import numpy as np
from scipy import sparse


class NegativeSampler:
    """Draw items that are not training positives of a given user.

    Only training data is consulted, so a validation or test item can be drawn
    as a negative. Excluding them would leak held-out information.
    """

    def __init__(self, train: sparse.csr_matrix, seed: int) -> None:
        """Index every training (user, item) pair as one sorted integer key."""
        pairs = (train > 0).tocoo()
        n_users, self.n_items = train.shape
        if (np.bincount(pairs.row, minlength=n_users) >= self.n_items).any():
            raise ValueError("A user has every item as a positive; no negative can be drawn")
        self.keys = np.sort(pairs.row.astype(np.int64) * self.n_items + pairs.col)
        self.rng = np.random.default_rng(seed)

    def is_positive(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        """Boolean mask: is (users[n], items[n]) a training pair?"""
        keys = users.astype(np.int64) * self.n_items + items
        position = np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)
        return self.keys[position] == keys

    def sample(self, users: np.ndarray) -> np.ndarray:
        """Return one negative item per entry of `users`, redrawing collisions."""
        items = self.rng.integers(self.n_items, size=len(users))
        clash = self.is_positive(users, items)
        while clash.any():
            items[clash] = self.rng.integers(self.n_items, size=int(clash.sum()))
            clash = self.is_positive(users, items)
        return items
