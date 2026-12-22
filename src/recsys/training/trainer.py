"""DAE training with validation-based early stopping."""

import json
import platform
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from recsys.data.dataset import ProcessedData
from recsys.evaluation.evaluator import evaluate
from recsys.models.dae import DenoisingAutoEncoder
from recsys.seed import resolve_device, set_seed
from recsys.training.checkpoint import save_checkpoint
from recsys.training.losses import weighted_bce


def new_run_dir(root: str | Path, name: str) -> Path:
    """Create a unique directory so earlier results are never overwritten."""
    path = Path(root) / "runs" / f"{name}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def train_dae(data: ProcessedData, config: dict) -> dict:
    """Train on the train split, select on validation, and return a run summary."""
    settings = config["dae"]
    seed = config["project"]["seed"]
    set_seed(seed)
    device = resolve_device(settings["device"])
    run_dir = new_run_dir(config["outputs"]["root_dir"], "dae")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    environment = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device),
    }
    (run_dir / "environment.json").write_text(json.dumps(environment), encoding="utf-8")

    model = DenoisingAutoEncoder(
        data.train.shape[1], settings["hidden_dim"], settings["corruption"]
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    order = np.random.default_rng(seed)
    k_values = config["evaluation"]["k_values"]
    key = f"ndcg@{config['evaluation']['selection_k']}"
    best, best_epoch, history = -1.0, 0, []

    for epoch in range(1, settings["epochs"] + 1):
        model.train()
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

        metrics = evaluate(model, data, "validation", k_values, settings["batch_size"])
        history.append(
            {"epoch": epoch, "loss": total / len(users),
             "learning_rate": settings["learning_rate"], **metrics}
        )
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"epoch {epoch:3d}  loss {total / len(users):9.3f}  val {key} {metrics[key]:.4f}")

        if metrics[key] > best:
            best, best_epoch = metrics[key], epoch
            save_checkpoint(run_dir / "best.pt", model, data.item_ids, epoch, best)
        elif epoch - best_epoch >= settings["patience"]:
            break

    return {
        "run_dir": str(run_dir),
        "checkpoint": str(run_dir / "best.pt"),
        "best_epoch": best_epoch,
        f"validation_{key}": best,
    }
