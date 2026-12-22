"""Training loops with validation-based early stopping."""

import json
import platform
import sys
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
from recsys.models.multvae import MultVAE
from recsys.seed import resolve_device, set_seed
from recsys.training.batching import SparseBatcher
from recsys.training.checkpoint import save_checkpoint
from recsys.training.losses import bpr_loss, gaussian_kl, multinomial_nll, weighted_bce
from recsys.training.sampling import NegativeSampler
from recsys.training.schedules import linear_beta


def new_run_dir(root: str | Path, name: str) -> Path:
    """Create a unique directory so earlier results are never overwritten."""
    path = Path(root) / "runs" / f"{name}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def make_optimizer(model: nn.Module, settings: dict, device: torch.device) -> torch.optim.Adam:
    """Adam, using the faster fused kernel on a GPU."""
    return torch.optim.Adam(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings.get("weight_decay", 0.0),
        fused=device.type == "cuda",
    )


def fit(
    model: nn.Module,
    train_epoch: Callable[[int], dict[str, float]],
    data: ProcessedData,
    config: dict,
    patience_from: int = 1,
) -> dict:
    """Shared loop: train one epoch, validate, keep the best model, stop early.

    `train_epoch(epoch)` runs one pass over the training data and returns the mean
    `loss`, plus any other values to log. Patience is not counted before epoch
    `patience_from`, although the best model may come from any epoch.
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
    best, best_epoch, best_stats, history = -1.0, 0, {}, []
    log_every = config["outputs"].get("log_every", 1)
    started = time.perf_counter()

    for epoch in range(1, settings["epochs"] + 1):
        epoch_started = time.perf_counter()
        model.train()
        stats = train_epoch(epoch)
        metrics = evaluate(model, data, "validation", k_values)
        history.append(
            {"epoch": epoch, **stats, "learning_rate": settings["learning_rate"],
             "seconds": time.perf_counter() - epoch_started, **metrics}
        )
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        beta = f"  beta {stats['beta']:.3f}" if "beta" in stats else ""
        if epoch == 1 or epoch % log_every == 0:
            print(f"epoch {epoch:3d}  loss {stats['loss']:9.4f}{beta}  val {key} {metrics[key]:.4f}")

        if metrics[key] > best:
            best, best_epoch, best_stats = metrics[key], epoch, stats
            save_checkpoint(run_dir / "best.pt", model, data, epoch, best)
        elif epoch - max(best_epoch, patience_from) >= settings["patience"]:
            break

    print(f"{model.name}: {len(history)} epochs, best val {key} {best:.4f} at epoch {best_epoch}")
    summary = {
        "run_dir": str(run_dir),
        "checkpoint": str(run_dir / "best.pt"),
        "best_epoch": best_epoch,
        f"validation_{key}": best,
        f"final_validation_{key}": history[-1][key],
        "epochs_run": len(history),
        **{f"{name}_at_best_epoch": best_stats[name] for name in ("beta", "kl")
           if name in best_stats},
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
    optimizer = make_optimizer(model, settings, device)
    order = np.random.default_rng(config["project"]["seed"])
    batches = SparseBatcher(data.train, device)

    def train_epoch(epoch: int) -> dict[str, float]:
        """One pass over all users."""
        users = torch.as_tensor(order.permutation(data.train.shape[0]), device=device)
        total = torch.zeros((), dtype=torch.float64, device=device)  # synced once per epoch
        for start in range(0, len(users), settings["batch_size"]):
            batch = users[start : start + settings["batch_size"]]
            x = batches(batch)
            loss = weighted_bce(model(x), x, settings["negative_weight"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        return {"loss": total.item() / len(users)}

    return fit(model, train_epoch, data, config)


def train_bpr_mf(data: ProcessedData, config: dict) -> dict:
    """Train BPR-MF on (user, positive, sampled negative) triples."""
    settings = config["bpr_mf"]
    seed = config["project"]["seed"]
    set_seed(seed)
    device = resolve_device(settings["device"])
    model = BPRMF(*data.train.shape, settings["factors"]).to(device)
    optimizer = make_optimizer(model, settings, device)
    pairs = data.train.tocoo()
    users, items = pairs.row.astype(np.int64), pairs.col.astype(np.int64)
    sampler = NegativeSampler(data.train, seed)
    order = np.random.default_rng(seed + 1)
    user_tensor = torch.as_tensor(users, device=device)
    item_tensor = torch.as_tensor(items, device=device)

    def train_epoch(epoch: int) -> dict[str, float]:
        """One pass over all positive pairs, each with a fresh negative."""
        permutation = torch.as_tensor(order.permutation(len(users)), device=device)
        negatives = torch.as_tensor(sampler.sample(users), device=device)  # one copy per epoch
        total = torch.zeros((), dtype=torch.float64, device=device)
        for start in range(0, len(users), settings["batch_size"]):
            batch = permutation[start : start + settings["batch_size"]]
            triple = (a[batch] for a in (user_tensor, item_tensor, negatives))
            loss = bpr_loss(*model(*triple), settings["regularization"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        return {"loss": total.item() / len(users)}

    return fit(model, train_epoch, data, config)


def train_multvae(data: ProcessedData, config: dict) -> dict:
    """Train Mult-VAE by minimising the negative ELBO: NLL + beta * KL.

    Beta is constant within an epoch. Because it changes between epochs, `loss`
    values are not comparable along the annealing ramp; compare `nll` and `kl`.
    """
    settings = config["multvae"]
    anneal, beta_max = settings["anneal_epochs"], settings["beta_max"]
    set_seed(config["project"]["seed"])
    device = resolve_device(settings["device"])
    model = MultVAE(
        data.train.shape[1], settings["hidden_dims"], settings["latent_dim"], settings["dropout"]
    ).to(device)
    optimizer = make_optimizer(model, settings, device)
    order = np.random.default_rng(config["project"]["seed"])
    if settings["epochs"] <= anneal:
        print(f"Warning: beta never reaches {beta_max}: epochs <= anneal_epochs", file=sys.stderr)
    batches = SparseBatcher(data.train, device)

    def train_epoch(epoch: int) -> dict[str, float]:
        """One pass over all users with this epoch's beta."""
        beta = linear_beta(epoch - 1, anneal, beta_max)  # the schedule counts from 0
        users = torch.as_tensor(order.permutation(data.train.shape[0]), device=device)
        totals = torch.zeros(2, dtype=torch.float64, device=device)  # nll, kl
        for start in range(0, len(users), settings["batch_size"]):
            batch = users[start : start + settings["batch_size"]]
            x = batches(batch)
            logits, mu, logvar = model(x)
            nll, kl = multinomial_nll(logits, x), gaussian_kl(mu, logvar)
            optimizer.zero_grad()
            (nll + beta * kl).backward()
            optimizer.step()
            totals += torch.stack([nll, kl]).detach() * len(batch)
        nll, kl = (totals / len(users)).tolist()
        return {"loss": nll + beta * kl, "nll": nll, "kl": kl, "beta": beta}

    # Epoch anneal + 1 is the first one at full beta: count patience from there.
    return fit(model, train_epoch, data, config, patience_from=anneal + 1)
