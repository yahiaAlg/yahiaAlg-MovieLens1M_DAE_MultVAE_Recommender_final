"""Matrix factorisation trained with Bayesian Personalized Ranking (Rendle et al., 2009)."""

import numpy as np
import torch
from scipy import sparse
from torch import nn


class BPRMF(nn.Module):
    """One vector per user and per item; their dot product is the preference score."""

    name = "bpr_mf"

    def __init__(self, n_users: int, n_items: int, factors: int = 64) -> None:
        """Create small random user and item embeddings."""
        super().__init__()
        self.config = {"n_users": n_users, "n_items": n_items, "factors": factors}
        self.user_factors = nn.Embedding(n_users, factors)
        self.item_factors = nn.Embedding(n_items, factors)
        nn.init.normal_(self.user_factors.weight, std=0.01)
        nn.init.normal_(self.item_factors.weight, std=0.01)

    def forward(
        self, users: torch.Tensor, positives: torch.Tensor, negatives: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return positive scores, negative scores and each triple's squared norm."""
        p = self.user_factors(users)
        q_positive = self.item_factors(positives)
        q_negative = self.item_factors(negatives)
        norm = (p.square() + q_positive.square() + q_negative.square()).sum(dim=1)
        return (p * q_positive).sum(dim=1), (p * q_negative).sum(dim=1), norm

    @torch.no_grad()
    def score(self, user_indices: np.ndarray, history: sparse.csr_matrix) -> np.ndarray:
        """Score all items from the user's learned vector (`history` is not used)."""
        users = torch.as_tensor(np.asarray(user_indices), device=self.user_factors.weight.device)
        return (self.user_factors(users) @ self.item_factors.weight.T).cpu().numpy()
