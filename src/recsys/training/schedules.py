"""Schedules for the KL weight beta."""


def linear_beta(epoch: int, anneal_epochs: int = 200, beta_max: float = 1.0) -> float:
    """Return beta for a zero-based epoch.

    Beta grows as epoch / anneal_epochs (0 in the first epoch) and is capped at
    `beta_max`. `anneal_epochs=0` means no annealing: beta is always `beta_max`.
    """
    if epoch < 0 or anneal_epochs < 0 or beta_max < 0:
        raise ValueError("epoch, anneal_epochs and beta_max must not be negative")
    if anneal_epochs == 0:
        return float(beta_max)
    return float(min(beta_max, epoch / anneal_epochs))
