"""Denoising autoencoder for implicit-feedback collaborative filtering."""

import numpy as np
import torch
from scipy import sparse
from torch import nn
from torch.nn import functional as F


class DenoisingAutoEncoder(nn.Module):
    """Encode a corrupted user history and reconstruct one logit per item."""

    name = "dae"

    def __init__(self, n_items: int, hidden_dim: int = 200, corruption: float = 0.5) -> None:
        """Create a one-hidden-layer encoder and decoder."""
        super().__init__()
        if not 0.0 <= corruption < 1.0:
            raise ValueError("corruption must be in [0, 1)")
        self.config = {"n_items": n_items, "hidden_dim": hidden_dim, "corruption": corruption}
        self.encoder = nn.Linear(n_items, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, n_items)

    def corrupt(self, x: torch.Tensor) -> torch.Tensor:
        """Hide each entry with probability `corruption`; only in training mode."""
        if not self.training or self.config["corruption"] == 0.0:
            return x
        return x * (torch.rand_like(x) >= self.config["corruption"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map histories [batch, n_items] to item logits [batch, n_items]."""
        if x.ndim != 2 or x.shape[1] != self.config["n_items"]:
            raise ValueError(f"expected shape [batch, {self.config['n_items']}], got {x.shape}")
        hidden = torch.tanh(self.encoder(F.normalize(self.corrupt(x), dim=1)))
        return self.decoder(hidden)

    @torch.no_grad()
    def score(self, user_indices: np.ndarray, history: sparse.csr_matrix) -> np.ndarray:
        """Score all items without corruption."""
        was_training = self.training
        self.eval()
        device = self.encoder.weight.device
        x = torch.from_numpy((history > 0).astype(np.float32).toarray()).to(device)
        scores = self(x).cpu().numpy()
        self.train(was_training)
        return scores
