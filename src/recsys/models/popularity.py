"""Popularity recommender: a sanity check, not a required baseline."""

import numpy as np
from scipy import sparse


class Popularity:
    """Give every user the items with the most training interactions."""

    def fit(self, train: sparse.csr_matrix) -> "Popularity":
        """Count training users per item."""
        self.counts = np.asarray((train > 0).sum(axis=0), dtype=np.float64).ravel()
        return self

    def score(self, user_indices: np.ndarray, history: sparse.csr_matrix) -> np.ndarray:
        """Return the same item counts for every requested user."""
        return np.tile(self.counts, (len(user_indices), 1))
