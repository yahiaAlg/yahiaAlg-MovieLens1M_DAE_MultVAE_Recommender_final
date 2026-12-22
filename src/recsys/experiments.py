"""The beta-annealing study (experiments E4 to E6). Uses validation data only."""

import copy

import pandas as pd

from recsys.data.dataset import ProcessedData
from recsys.evaluation.evaluator import evaluate
from recsys.training.checkpoint import load_model
from recsys.training.trainer import new_run_dir, train_multvae


def run_beta_study(data: ProcessedData, config: dict) -> dict:
    """Train one Mult-VAE per entry of `config['beta_study']` and tabulate them.

    Each entry overrides keys of the `multvae` section; everything else,
    including the seed and the split, is identical between runs.
    """
    study_dir = new_run_dir(config["outputs"]["root_dir"], "beta-study")
    table_path = study_dir / "beta_study.csv"
    selection = f"ndcg@{config['evaluation']['selection_k']}"
    rows = []
    for condition, overrides in config["beta_study"].items():
        run_config = copy.deepcopy(config)
        run_config["multvae"].update(overrides)
        print(f"=== {condition} ===")
        result = train_multvae(data, run_config)
        model = load_model(result["checkpoint"], data)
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
