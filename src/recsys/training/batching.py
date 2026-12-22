"""Dense minibatches built on the training device from a sparse matrix."""

import numpy as np
import torch
from scipy import sparse


class SparseBatcher:
    """Keep the sparse arrays on the device and make only each minibatch dense.

    On a GPU this avoids building every batch on the CPU and copying it over.
    """

    def __init__(self, matrix: sparse.csr_matrix, device: torch.device | str) -> None:
        """Copy the CSR arrays to `device` once."""
        matrix = matrix.tocsr()
        self.n_items = matrix.shape[1]
        self.indptr = torch.as_tensor(matrix.indptr.astype(np.int64), device=device)
        self.indices = torch.as_tensor(matrix.indices.astype(np.int64), device=device)
        self.values = torch.as_tensor(matrix.data.astype(np.float32), device=device)

    def __call__(self, users: torch.Tensor) -> torch.Tensor:
        """Return the dense rows [len(users), n_items] of the requested users."""
        device = self.indptr.device
        starts = self.indptr[users]
        counts = self.indptr[users + 1] - starts
        rows = torch.repeat_interleave(torch.arange(len(users), device=device), counts)
        # Where each stored entry of the requested rows sits in `indices` and `values`.
        offsets = starts - (torch.cumsum(counts, dim=0) - counts)
        positions = torch.arange(len(rows), device=device) + offsets[rows]
        dense = torch.zeros(len(users), self.n_items, device=device)
        dense[rows, self.indices[positions]] = self.values[positions]
        return dense
