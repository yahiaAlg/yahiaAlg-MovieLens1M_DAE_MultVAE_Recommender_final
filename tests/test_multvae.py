"""Mult-VAE: schedule, losses, sampling, gradients and end-to-end runs on synthetic data."""

import numpy as np
import pandas as pd
import pytest
import torch

from recsys.experiments import run_beta_study
from recsys.models.multvae import MultVAE
from recsys.recommendation.recommend import recommend_for_user
from recsys.training.checkpoint import load_model
from recsys.training.losses import gaussian_kl, multinomial_nll
from recsys.training.schedules import linear_beta
from recsys.training.trainer import train_multvae


def test_beta_schedule():
    assert [linear_beta(e, 200) for e in (0, 100, 200, 300)] == [0.0, 0.5, 1.0, 1.0]
    values = [linear_beta(e, 7) for e in range(20)]
    assert values == sorted(values)
    assert linear_beta(0, 0) == 1.0  # no annealing
    assert linear_beta(500, 200, beta_max=0.2) == 0.2
    with pytest.raises(ValueError):
        linear_beta(-1, 200)


def test_loss_values():
    zero = torch.zeros(1, 3)
    assert gaussian_kl(zero, zero).item() == 0.0
    assert gaussian_kl(torch.tensor([[1.0]]), torch.tensor([[0.0]])).item() == pytest.approx(0.5)
    target = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    assert multinomial_nll(torch.zeros(1, 4), target).item() == pytest.approx(2 * np.log(4))


def test_shapes_and_sampling_only_in_training():
    torch.manual_seed(0)
    model = MultVAE(10, hidden_dims=[6], latent_dim=4, dropout=0.0)
    x = torch.zeros(3, 10)
    x[:, :2] = 1
    logits, mu, logvar = model(x)
    assert logits.shape == (3, 10) and mu.shape == logvar.shape == (3, 4)
    assert not torch.equal(model(x)[0], model(x)[0])
    model.eval()
    assert torch.equal(model(x)[0], model(x)[0])


def test_gradient_flows_through_the_sample():
    torch.manual_seed(0)
    model = MultVAE(10, hidden_dims=[6], latent_dim=4)
    x = torch.zeros(3, 10)
    x[:, :2] = 1
    logits, _, _ = model(x)
    multinomial_nll(logits, x).backward()  # no KL term: logvar is reached only through z
    assert model.logvar.weight.grad.abs().sum() > 0
    assert model.encoder[0].weight.grad.abs().sum() > 0


def test_train_logs_beta_reloads_and_recommends(config, data):
    result = train_multvae(data, config)
    history = pd.read_csv(f"{result['run_dir']}/history.csv")
    assert history["beta"].tolist() == [0.0, 0.5, 1.0]
    assert np.isfinite(history[["loss", "nll", "kl"]].to_numpy()).all()
    assert (history["kl"] >= 0).all()
    model = load_model(result["checkpoint"], data)
    users = np.arange(5)
    np.testing.assert_array_equal(
        model.score(users, data.train[users]),
        load_model(result["checkpoint"], data).score(users, data.train[users]),
    )
    recommended = recommend_for_user(model, int(data.user_ids[0]), data, 5)
    seen = (data.train[0] + data.validation[0] + data.test[0]).indices
    assert {row["item_id"] for row in recommended}.isdisjoint(data.item_ids[seen].tolist())


def test_early_stopping_waits_for_annealing(config, data):
    # With no learning the metric never improves after epoch 1.
    config["multvae"].update(learning_rate=0.0, anneal_epochs=5, patience=1, epochs=20)
    result = train_multvae(data, config)
    assert result["best_epoch"] == 1
    assert result["epochs_run"] == 7  # beta is 1 from epoch 6, then one epoch of patience


def test_beta_study_runs_every_condition(config, data):
    config["beta_study"] = {"linear": {"anneal_epochs": 2}, "fixed": {"anneal_epochs": 0}}
    result = run_beta_study(data, config)
    table = pd.read_csv(result["table"])
    assert table["condition"].tolist() == ["linear", "fixed"]
    assert table.loc[1, "beta_at_best_epoch"] == 1.0
    assert {"recall@10", "ndcg@50"} <= set(table.columns)
    assert config["multvae"]["anneal_epochs"] == 2  # overrides do not leak
