"""Experiment suite: training or reusing runs, the beta study and the model comparison."""

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from recsys.data.dataset import ProcessedData
from recsys.evaluation.evaluator import evaluate, rank_items
from recsys.models.itemknn import ItemKNN
from recsys.models.popularity import Popularity
from recsys.seed import resolve_device
from recsys.training.checkpoint import load_model
from recsys.training.trainer import new_run_dir, train_bpr_mf, train_dae, train_multvae
from recsys.visualization.plots import plot_beta_study, plot_comparison, plot_learning_curves

TRAINERS = {"bpr_mf": train_bpr_mf, "dae": train_dae, "multvae": train_multvae}


def settings_key(name: str, config: dict) -> dict:
    """The settings that change a model's result (device and folder names do not)."""
    ignored = {"device", "raw_dir", "processed_dir"}
    return {
        section: {k: v for k, v in config[section].items() if k not in ignored}
        for section in (name, "data", "project", "evaluation")
    }


def find_run(name: str, config: dict) -> dict | None:
    """Return the summary of the newest finished run with the same settings, if any.

    Code changes are not detected: train again after editing a model or a loss.
    """
    folders = sorted(Path(config["outputs"]["root_dir"], "runs").glob(f"{name}-*"), reverse=True)
    for folder in folders:
        files = [folder / f for f in ("summary.json", "config.yaml", "best.pt")]
        if not all(f.is_file() for f in files):
            continue  # an interrupted run
        saved = yaml.safe_load(files[1].read_text(encoding="utf-8"))
        if name in saved and settings_key(name, saved) == settings_key(name, config):
            summary = json.loads(files[0].read_text(encoding="utf-8"))
            # The folder may have moved (for example to another machine or to Drive).
            return {**summary, "run_dir": str(folder), "checkpoint": str(files[2])}
    return None


def train_or_reuse(name: str, data: ProcessedData, config: dict, reuse: bool = False) -> dict:
    """Train one model, or with `reuse` return a matching finished run."""
    found = find_run(name, config) if reuse else None
    if found:
        print(f"Reusing {found['run_dir']}")
        return found
    return TRAINERS[name](data, config)


def model_size(model) -> dict[str, float]:
    """Number of stored values and their size in megabytes."""
    if isinstance(model, torch.nn.Module):
        arrays = list(model.parameters())
        count = sum(a.numel() for a in arrays)
        size = sum(a.numel() * a.element_size() for a in arrays)
    elif isinstance(model, ItemKNN):
        w = model.weights
        count, size = w.nnz, w.data.nbytes + w.indices.nbytes + w.indptr.nbytes
    else:
        count, size = model.counts.size, model.counts.nbytes
    return {"parameters": int(count), "size_mb": size / 1e6}


def latency_ms(
    model, data: ProcessedData, device: torch.device | str = "cpu", users: int = 100
) -> float:
    """Median time to score and rank the catalogue for one user."""
    chosen = np.random.default_rng(0).choice(
        data.train.shape[0], size=min(users, data.train.shape[0]), replace=False
    )
    times = []
    for user in [chosen[0], *chosen]:  # the first call is a warm-up
        batch = np.array([user])
        started = time.perf_counter()
        rank_items(model.score(batch, data.train[batch]), data.train[batch], 10, device)
        times.append(time.perf_counter() - started)
    return float(np.median(times[1:]) * 1000)


def compare_models(
    data: ProcessedData, config: dict, runs: dict[str, dict], split: str = "validation",
    device: torch.device | str = "cpu",
) -> pd.DataFrame:
    """One row per model: ranking metrics, size, latency and training time.

    `runs` maps a model name to the summary of its training run.
    """
    fitted = {
        "popularity (sanity)": lambda: Popularity().fit(data.train),
        "item-knn": lambda: ItemKNN(config["itemknn"]["neighbors"]).fit(data.train),
    }
    builders = dict(fitted)
    for name, run in runs.items():
        builders[name] = lambda run=run: load_model(run["checkpoint"], data, str(device))
    rows = []
    for name, build in builders.items():
        started = time.perf_counter()
        model = build()
        seconds = time.perf_counter() - started if name in fitted else runs[name]["training_seconds"]
        rows.append(
            {
                "model": name, "split": split, "seed": config["project"]["seed"],
                **evaluate(model, data, split, config["evaluation"]["k_values"], device=device),
                **model_size(model),
                "latency_ms": latency_ms(model, data, device),
                "training_seconds": seconds,
            }
        )
    return pd.DataFrame(rows)


def read_histories(run_dirs: dict[str, str]) -> dict[str, pd.DataFrame]:
    """Load the history.csv of each labelled run."""
    return {label: pd.read_csv(Path(d) / "history.csv") for label, d in run_dirs.items()}


def make_plots(
    folder: str | Path, config: dict, table: pd.DataFrame, runs: dict[str, dict],
    study: str | Path | None = None,
) -> list[Path]:
    """Write the figures of the comparison into `folder` and return their paths."""
    folder = Path(folder)
    key = f"ndcg@{config['evaluation']['selection_k']}"
    paths = [
        plot_comparison(table, config["evaluation"]["k_values"], folder / "comparison.png"),
        plot_learning_curves(
            read_histories({name: run["run_dir"] for name, run in runs.items()}),
            key, folder / "learning_curves.png",
        ),
    ]
    if study:
        rows = pd.read_csv(study)
        histories = read_histories(
            {r.condition: str(Path(r.checkpoint).parent) for r in rows.itertuples()}
        )
        paths.append(plot_beta_study(histories, key, folder / "beta_study.png"))
    return paths


def run_experiments(
    data: ProcessedData, config: dict, split: str = "validation", reuse: bool = False,
    beta_study: bool = True,
) -> dict:
    """Train every model, run the beta study, compare them and draw the figures.

    Models are chosen on validation; `split` only selects the data of the final table.
    """
    device = resolve_device(config["multvae"]["device"])
    runs = {name: train_or_reuse(name, data, config, reuse) for name in TRAINERS}
    study = run_beta_study(data, config, reuse=True if reuse else "main")["table"] \
        if beta_study else None
    folder = new_run_dir(config["outputs"]["root_dir"], "experiments")
    table = compare_models(data, config, runs, split, device)
    table.to_csv(folder / f"comparison_{split}.csv", index=False)
    (folder / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    plots = make_plots(folder, config, table, runs, study)
    print(table.to_string(index=False, float_format="%.4f"))
    return {"run_dir": str(folder), "beta_study": study, "plots": [str(p) for p in plots]}


def run_beta_study(data: ProcessedData, config: dict, reuse: bool | str = False) -> dict:
    """Train one Mult-VAE per entry of `config['beta_study']` and tabulate them.

    Each entry overrides keys of the `multvae` section; everything else,
    including the seed and the split, is identical between runs.
    `reuse=True` reuses any matching finished run; `reuse="main"` only reuses the
    run for the unchanged `multvae` section, which the caller has just made.
    """
    study_dir = new_run_dir(config["outputs"]["root_dir"], "beta-study")
    table_path = study_dir / "beta_study.csv"
    selection = f"ndcg@{config['evaluation']['selection_k']}"
    rows = []
    for condition, overrides in config["beta_study"].items():
        run_config = copy.deepcopy(config)
        run_config["multvae"].update(overrides)
        print(f"=== {condition} ===")
        same_as_main = run_config["multvae"] == config["multvae"]
        allowed = reuse is True or (reuse == "main" and same_as_main)
        result = train_or_reuse("multvae", data, run_config, allowed)
        device = resolve_device(run_config["multvae"]["device"])
        model = load_model(result["checkpoint"], data, str(device))
        rows.append(
            {
                "condition": condition,
                "anneal_epochs": run_config["multvae"]["anneal_epochs"],
                "beta_max": run_config["multvae"]["beta_max"],
                "seed": config["project"]["seed"],
                "epochs_run": result["epochs_run"],
                "best_epoch": result["best_epoch"],
                "beta_at_best_epoch": result["beta_at_best_epoch"],
                "kl_at_best_epoch": result["kl_at_best_epoch"],
                f"final_{selection}": result[f"final_validation_{selection}"],
                **evaluate(model, data, "validation", config["evaluation"]["k_values"]),
                "training_seconds": result["training_seconds"],
                "checkpoint": result["checkpoint"],
            }
        )
        pd.DataFrame(rows).to_csv(table_path, index=False)  # keep partial results
    shown = pd.DataFrame(rows).drop(columns="checkpoint")
    print(shown.to_string(index=False, float_format="%.4f"))
    return {"table": str(table_path), "conditions": len(rows)}
