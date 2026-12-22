"""Loss functions."""

import torch
from torch.nn import functional as F


def bpr_loss(
    positive: torch.Tensor, negative: torch.Tensor, squared_norm: torch.Tensor, reg: float
) -> torch.Tensor:
    """Mean of -log sigmoid(positive - negative) plus L2 on the vectors used.

    A batch mean is used instead of the sum in the formula; this only rescales.
    """
    return (-F.logsigmoid(positive - negative) + reg * squared_norm).mean()


def weighted_bce(logits: torch.Tensor, target: torch.Tensor, negative_weight: float) -> torch.Tensor:
    """Binary cross-entropy, summed over items and averaged over users.

    Positives have weight 1. Unobserved items may be undiscovered likes, so
    they get the smaller `negative_weight`.
    """
    positive = (target > 0).to(logits.dtype)
    weight = positive + (1.0 - positive) * negative_weight
    loss = F.binary_cross_entropy_with_logits(logits, positive, weight=weight, reduction="none")
    return loss.sum(dim=1).mean()
