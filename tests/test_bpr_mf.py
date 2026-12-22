"""BPR-MF: sampling, loss, gradients and an end-to-end run on synthetic data."""

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import sparse

from recsys.evaluation.evaluator import evaluate
from recsys.models.bpr_mf import BPRMF
from recsys.recommendation.recommend import recommend_for_user
from recsys.training.checkpoint import load_model
from recsys.training.losses import bpr_loss
from recsys.training.sampling import NegativeSampler
from recsys.training.trainer import train_bpr_mf


def test_negatives_are_never_training_positives():
    train = sparse.csr_matrix(np.array([[1, 1, 1, 0], [0, 1, 0, 0]], dtype=np.float32))
    users = np.array([0, 1] * 500)
    negatives = NegativeSampler(train, seed=0).sample(users)
    assert set(negatives[users == 0]) == {3}  # the only unobserved item of user 0
    assert set(negatives[users == 1]) == {0, 2, 3}


def test_sampler_rejects_user_with_every_item():
    with pytest.raises(ValueError):
        NegativeSampler(sparse.csr_matrix(np.ones((1, 3))), seed=0)


def test_loss_values_and_gradients():
    zero = torch.zeros(2)
    assert bpr_loss(zero, zero, zero, 0.1).item() == pytest.approx(np.log(2))
    assert bpr_loss(zero + 3, zero, zero, 0.0) < bpr_loss(zero, zero + 3, zero, 0.0)
    model = BPRMF(3, 5, factors=4)
    triple = torch.tensor([0, 1]), torch.tensor([2, 3]), torch.tensor([4, 0])
    loss = bpr_loss(*model(*triple), 1e-4)
    loss.backward()
    assert torch.isfinite(loss) and model.user_factors.weight.grad.abs().sum() > 0


def test_train_reload_evaluate_and_recommend(config, data):
    result = train_bpr_mf(data, config)
    model = load_model(result["checkpoint"], data)
    metrics = evaluate(model, data, "validation", config["evaluation"]["k_values"])
    assert metrics["ndcg@20"] == pytest.approx(result["validation_ndcg@20"])
    assert result["parameters"] == 8 * (data.train.shape[0] + data.train.shape[1])
    recommended = recommend_for_user(model, int(data.user_ids[3]), data, 5)
    seen = (data.train[3] + data.validation[3] + data.test[3]).indices
    assert {row["item_id"] for row in recommended}.isdisjoint(data.item_ids[seen].tolist())


def test_same_seed_gives_same_training_history(config, data):
    histories = [
        pd.read_csv(f"{train_bpr_mf(data, config)['run_dir']}/history.csv") for _ in range(2)
    ]
    np.testing.assert_allclose(histories[0]["loss"], histories[1]["loss"])
    np.testing.assert_allclose(histories[0]["ndcg@20"], histories[1]["ndcg@20"])


def test_checkpoint_from_other_data_is_rejected(config, data):
    result = train_bpr_mf(data, config)
    data.user_ids = data.user_ids + 1
    with pytest.raises(ValueError):
        load_model(result["checkpoint"], data)
