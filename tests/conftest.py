"""Shared fixtures."""

import copy
from pathlib import Path

import pytest
from synthetic import write_synthetic_movielens

from recsys.config import load_config
from recsys.data.dataset import load_processed, prepare_dataset

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config(tmp_path) -> dict:
    """Default configuration redirected to a temporary synthetic dataset."""
    cfg = copy.deepcopy(load_config(ROOT / "configs" / "default.yaml"))
    write_synthetic_movielens(tmp_path / "raw")
    cfg["data"]["raw_dir"] = str(tmp_path / "raw")
    cfg["data"]["processed_dir"] = str(tmp_path / "processed")
    cfg["outputs"]["root_dir"] = str(tmp_path / "outputs")
    cfg["dae"].update(hidden_dim=16, batch_size=16, epochs=3, device="cpu")
    cfg["bpr_mf"].update(factors=8, batch_size=64, epochs=3, device="cpu")
    cfg["multvae"].update(
        hidden_dims=[16], latent_dim=8, batch_size=16, epochs=3, anneal_epochs=2, device="cpu"
    )
    return cfg


@pytest.fixture
def data(config):
    """Processed synthetic data."""
    prepare_dataset(config)
    return load_processed(config["data"]["processed_dir"])
