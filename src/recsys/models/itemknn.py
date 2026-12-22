"""Item-based nearest neighbours with cosine similarity."""

import numpy as np
from scipy import sparse


class ItemKNN:
    """Score an item by its similarity to the items in the user's history."""

    def __init__(self, neighbors: int = 100) -> None:
        """Keep `neighbors` most similar items for each item."""
        if neighbors < 1:
            raise ValueError("neighbors must be at least 1")
        self.neighbors = neighbors

    def fit(self, train: sparse.csr_matrix) -> "ItemKNN":
        """Build the truncated item-item similarity matrix from training data only.

        The intermediate matrix is dense (items x items): about 400 MB for
        10,000 items.
        """
        binary = (train > 0).astype(np.float32)
        norms = np.sqrt(np.asarray(binary.sum(axis=0)).ravel())
        scale = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)
        normalized = binary @ sparse.diags(scale)
        similarity = (normalized.T @ normalized).toarray().astype(np.float32)
        np.fill_diagonal(similarity, 0.0)
        items = similarity.shape[0]
        k = min(self.neighbors, items)
        keep = np.argpartition(-similarity, k - 1, axis=1)[:, :k]
        rows = np.repeat(np.arange(items), k)
        values = similarity[rows, keep.ravel()]
        self.weights = sparse.csr_matrix((values, (rows, keep.ravel())), shape=similarity.shape)
        return self

    def score(self, user_indices: np.ndarray, history: sparse.csr_matrix) -> np.ndarray:
        """score[u, j] = sum of similarity(j, i) over the neighbours i in u's history."""
        return ((history > 0).astype(np.float32) @ self.weights.T).toarray()
