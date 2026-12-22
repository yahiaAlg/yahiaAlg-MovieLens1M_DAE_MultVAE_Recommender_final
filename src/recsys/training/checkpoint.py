"""Model persistence."""

from pathlib import Path

import torch
from torch import nn

from recsys.data.dataset import ProcessedData
from recsys.models.bpr_mf import BPRMF
from recsys.models.dae import DenoisingAutoEncoder
from recsys.models.multvae import MultVAE

MODELS = {model.name: model for model in (DenoisingAutoEncoder, BPRMF, MultVAE)}


def save_checkpoint(
    path: Path, model: nn.Module, data: ProcessedData, epoch: int, metric: float
) -> None:
    """Save weights together with what is needed to rebuild and verify the model."""
    torch.save(
        {
            "model": model.name,
            "state_dict": model.state_dict(),
            "model_config": model.config,
            "user_ids": data.user_ids.tolist(),
            "item_ids": data.item_ids.tolist(),
            "epoch": epoch,
            "validation_metric": metric,
        },
        path,
    )


def load_model(path: str | Path, data: ProcessedData, device: str = "cpu") -> nn.Module:
    """Rebuild a saved model and check that it matches the dataset's ID mappings."""
    saved = torch.load(path, map_location=device, weights_only=True)
    if (
        saved["item_ids"] != data.item_ids.tolist()
        or saved["user_ids"] != data.user_ids.tolist()
    ):
        raise ValueError("Checkpoint and processed data use different ID mappings")
    model = MODELS[saved["model"]](**saved["model_config"])
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()
