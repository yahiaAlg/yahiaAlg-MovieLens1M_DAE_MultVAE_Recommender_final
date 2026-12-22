"""DAE unit tests and an end-to-end run on synthetic data."""

import numpy as np
import pytest
import torch

from recsys.models.dae import DenoisingAutoEncoder
from recsys.recommendation.recommend import recommend_for_user
from recsys.training.checkpoint import load_dae
from recsys.training.losses import weighted_bce
from recsys.training.trainer import train_dae


def test_shapes_and_gradients():
    model = DenoisingAutoEncoder(10, hidden_dim=4)
    x = torch.zeros(3, 10)
    x[:, :2] = 1
    output = model(x)
    assert output.shape == (3, 10)
    loss = weighted_bce(output, x, 0.2)
    loss.backward()
    assert torch.isfinite(loss) and model.encoder.weight.grad.abs().sum() > 0


def test_corruption_only_in_training():
    torch.manual_seed(0)
    model = DenoisingAutoEncoder(1000, hidden_dim=4, corruption=0.5)
    x = torch.ones(1, 1000)
    assert 400 < model.train().corrupt(x).sum() < 600
    assert torch.equal(model.eval().corrupt(x), x)
    assert torch.equal(model(x), model(x))


def test_loss_down_weights_unobserved_items():
    logits, target = torch.zeros(1, 2), torch.tensor([[1.0, 0.0]])
    assert weighted_bce(logits, target, 0.2).item() == pytest.approx(1.2 * np.log(2))


def test_train_reload_and_recommend(config, data):
    result = train_dae(data, config)
    first = load_dae(result["checkpoint"], data.item_ids)
    second = load_dae(result["checkpoint"], data.item_ids)
    users = np.arange(5)
    np.testing.assert_array_equal(
        first.score(users, data.train[users]), second.score(users, data.train[users])
    )
    user_id = int(data.user_ids[0])
    recommended = {row["item_id"] for row in recommend_for_user(first, user_id, data, 10)}
    seen = (data.train[0] + data.validation[0] + data.test[0]).indices
    assert len(recommended) == 10
    assert recommended.isdisjoint(data.item_ids[seen].tolist())
