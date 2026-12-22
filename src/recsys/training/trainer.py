"""Training loops with validation-based early stopping."""

import json
import platform
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from recsys.data.dataset import ProcessedData
from recsys.evaluation.evaluator import evaluate
from recsys.models.bpr_mf import BPRMF
from recsys.models.dae import DenoisingAutoEncoder
from recsys.seed import resolve_device, set_seed
from recsys.training.checkpoint import save_checkpoint
from recsys.training.losses import bpr_loss, weighted_bce
from recsys.training.sampling import NegativeSampler


def new_run_dir(root: str | Path, name: str) -> Path:
    """Create a unique directory so earlier results are never overwritten."""
    path = Path(root) / "runs" / f"{name}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def fit(
    model: nn.Module, train_epoch: Callable[[], float], data: ProcessedData, config: dict
) -> dict:
    """Shared loop: train one epoch, validate, keep the best model, stop early.

    `train_epoch` runs one pass over the training data and returns the mean loss.
    Settings are read from the configuration section named after the model.
    """
    settings = config[model.name]
    run_dir = new_run_dir(config["outputs"]["root_dir"], model.name)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    environment = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(next(model.parameters()).device),
    }
    (run_dir / "environment.json").write_text(json.dumps(environment), encoding="utf-8")

    k_values = config["evaluation"]["k_values"]
    key = f"ndcg@{config['evaluation']['selection_k']}"
    best, best_epoch, history = -1.0, 0, []
    started = time.perf_counter()

    for epoch in range(1, settings["epochs"] + 1):
        epoch_started = time.perf_counter()
        model.train()
        loss = train_epoch()
        metrics = evaluate(model, data, "validation", k_values)
        history.append(
            {"epoch": epoch, "loss": loss, "learning_rate": settings["learning_rate"],
             "seconds": time.perf_counter() - epoch_started, **metrics}
        )
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"epoch {epoch:3d}  loss {loss:9.4f}  val {key} {metrics[key]:.4f}")

        if metrics[key] > best:
            best, best_epoch = metrics[key], epoch
            save_checkpoint(run_dir / "best.pt", model, data, epoch, best)
        elif epoch - best_epoch >= settings["patience"]:
            break

    summary = {
        "run_dir": str(run_dir),
        "checkpoint": str(run_dir / "best.pt"),
        "best_epoch": best_epoch,
        f"validation_{key}": best,
        "training_seconds": time.perf_counter() - started,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_dae(data: ProcessedData, config: dict) -> dict:
    """Train the denoising autoencoder on minibatches of users."""
    settings = config["dae"]
    set_seed(config["project"]["seed"])
    device = resolve_device(settings["device"])
    model = DenoisingAutoEncoder(
        data.train.shape[1], settings["hidden_dim"], settings["corruption"]
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    order = np.random.default_rng(config["project"]["seed"])

    def train_epoch() -> float:
        """One pass over all users."""
        users = order.permutation(data.train.shape[0])
        total = 0.0
        for start in range(0, len(users), settings["batch_size"]):
            batch = users[start : start + settings["batch_size"]]
            x = torch.from_numpy(data.train[batch].toarray()).to(device)
            loss = weighted_bce(model(x), x, settings["negative_weight"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        return total / len(users)

    return fit(model, train_epoch, data, config)


def train_bpr_mf(data: ProcessedData, config: dict) -> dict:
    """Train BPR-MF on (user, positive, sampled negative) triples."""
    settings = config["bpr_mf"]
    seed = config["project"]["seed"]
    set_seed(seed)
    device = resolve_device(settings["device"])
    model = BPRMF(*data.train.shape, settings["factors"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    pairs = data.train.tocoo()
    users, items = pairs.row.astype(np.int64), pairs.col.astype(np.int64)
    sampler = NegativeSampler(data.train, seed)
    order = np.random.default_rng(seed + 1)

    def train_epoch() -> float:
        """One pass over all positive pairs, each with a fresh negative."""
        permutation = order.permutation(len(users))
        negatives = sampler.sample(users)
        total = 0.0
        for start in range(0, len(users), settings["batch_size"]):
            batch = permutation[start : start + settings["batch_size"]]
            triple = (torch.from_numpy(a[batch]).to(device) for a in (users, items, negatives))
            loss = bpr_loss(*model(*triple), settings["regularization"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        return total / len(users)

    return fit(model, train_epoch, data, config)
