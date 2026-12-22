"""Device batching, ranking ties, run reuse, size, latency and the full suite."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from recsys.evaluation.evaluator import rank_items
from recsys.experiments import find_run, run_experiments, train_or_reuse
from recsys.training.batching import SparseBatcher


def test_batcher_matches_scipy():
    matrix = sparse.random(30, 12, density=0.2, format="lil", random_state=0, dtype=np.float32)
    matrix[4] = 0  # an empty row
    matrix = matrix.tocsr()
    users = np.array([7, 4, 0, 7, 29])
    batch = SparseBatcher(matrix, "cpu")(torch.from_numpy(users))
    np.testing.assert_array_equal(batch.numpy(), matrix[users].toarray())


def test_ranking_with_many_ties_matches_numpy_stable_order():
    scores = np.random.default_rng(0).integers(3, size=(5, 200)).astype(np.float32)
    none = sparse.csr_matrix(scores.shape)
    expected = np.argsort(-scores, axis=1, kind="stable")[:, :50]
    np.testing.assert_array_equal(np.stack(rank_items(scores, none, 50)), expected)


def test_reuse_needs_identical_settings(config, data):
    first = train_or_reuse("dae", data, config)
    assert train_or_reuse("dae", data, config, reuse=True)["run_dir"] == first["run_dir"]
    config["dae"]["device"] = "auto"  # the device does not change the settings
    assert find_run("dae", config)["run_dir"] == first["run_dir"]
    config["dae"]["corruption"] = 0.3
    assert find_run("dae", config) is None


def test_suite_writes_table_and_plots(config, data):
    config["beta_study"] = {"main": {}, "fixed": {"anneal_epochs": 0}}
    result = run_experiments(data, config)
    table = pd.read_csv(Path(result["run_dir"]) / "comparison_validation.csv")
    assert table["model"].tolist() == ["popularity (sanity)", "item-knn", "bpr_mf", "dae", "multvae"]
    assert (table[["parameters", "size_mb", "latency_ms"]] > 0).all().all()
    assert [Path(p).name for p in result["plots"]] == [
        "comparison.png", "learning_curves.png", "beta_study.png"
    ]
    assert all(Path(p).stat().st_size > 1000 for p in result["plots"])
    # The "main" condition is the model just trained, so only one extra Mult-VAE run exists.
    assert len(list(Path(config["outputs"]["root_dir"], "runs").glob("multvae-*"))) == 2
