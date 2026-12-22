"""Model persistence."""

from pathlib import Path

import numpy as np
import torch

from recsys.models.dae import DenoisingAutoEncoder


def save_checkpoint(
    path: Path, model: DenoisingAutoEncoder, item_ids: np.ndarray, epoch: int, metric: float
) -> None:
    """Save weights together with what is needed to rebuild and verify the model."""
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": model.config,
            "item_ids": item_ids.tolist(),
            "epoch": epoch,
            "validation_metric": metric,
        },
        path,
    )


def load_dae(path: str | Path, item_ids: np.ndarray, device: str = "cpu") -> DenoisingAutoEncoder:
    """Rebuild a DAE and check that it matches the dataset's item mapping."""
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved["item_ids"] != item_ids.tolist():
        raise ValueError("Checkpoint and processed data use different item mappings")
    model = DenoisingAutoEncoder(**saved["model_config"])
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()
