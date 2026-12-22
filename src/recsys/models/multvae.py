"""Multinomial variational autoencoder for collaborative filtering (Liang et al., 2018)."""

from collections.abc import Sequence

import numpy as np
import torch
from scipy import sparse
from torch import nn
from torch.nn import functional as F


def tanh_layers(sizes: Sequence[int]) -> nn.Sequential:
    """Linear + tanh for each consecutive pair of sizes."""
    layers = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(n_in, n_out), nn.Tanh()]
    return nn.Sequential(*layers)


class MultVAE(nn.Module):
    """Encode a history into a Gaussian over z, then decode z into item logits."""

    name = "multvae"

    def __init__(
        self,
        n_items: int,
        hidden_dims: Sequence[int] = (600,),
        latent_dim: int = 200,
        dropout: float = 0.5,
    ) -> None:
        """Create the encoder, the two posterior heads and the mirrored decoder."""
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        hidden_dims = list(hidden_dims)
        self.config = {
            "n_items": n_items, "hidden_dims": hidden_dims,
            "latent_dim": latent_dim, "dropout": dropout,
        }
        self.dropout = nn.Dropout(dropout)
        self.encoder = tanh_layers([n_items, *hidden_dims])
        encoded = hidden_dims[-1] if hidden_dims else n_items
        self.mu = nn.Linear(encoded, latent_dim)
        self.logvar = nn.Linear(encoded, latent_dim)
        sizes = [latent_dim, *reversed(hidden_dims)]
        self.decoder = nn.Sequential(tanh_layers(sizes), nn.Linear(sizes[-1], n_items))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the mean and log-variance of q(z|x), each [batch, latent_dim]."""
        if x.ndim != 2 or x.shape[1] != self.config["n_items"]:
            raise ValueError(f"expected shape [batch, {self.config['n_items']}], got {x.shape}")
        hidden = self.encoder(self.dropout(F.normalize(x, dim=1)))
        return self.mu(hidden), self.logvar(hidden)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample z = mu + sigma * noise in training; use the mean otherwise."""
        if not self.training:
            return mu
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (item logits [batch, n_items], mu, logvar)."""
        mu, logvar = self.encode(x)
        return self.decoder(self.reparameterize(mu, logvar)), mu, logvar

    @torch.no_grad()
    def score(self, user_indices: np.ndarray, history: sparse.csr_matrix) -> np.ndarray:
        """Score all items from the posterior mean, without dropout or sampling."""
        was_training = self.training
        self.eval()
        device = self.mu.weight.device
        x = torch.from_numpy((history > 0).astype(np.float32).toarray()).to(device)
        scores = self(x)[0].cpu().numpy()
        self.train(was_training)
        return scores
