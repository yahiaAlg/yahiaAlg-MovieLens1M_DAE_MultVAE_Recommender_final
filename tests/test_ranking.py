"""Hand-computed tests for metrics, ranking and baselines."""

import numpy as np
import pytest
from scipy import sparse

from recsys.evaluation.evaluator import evaluate, rank_items
from recsys.evaluation.metrics import ndcg_at_k, recall_at_k
from recsys.models.itemknn import ItemKNN
from recsys.models.popularity import Popularity


def test_metrics_single_relevant_item():
    ranked = [4, 7, 9]
    assert recall_at_k(ranked, [4], 3) == 1.0 and ndcg_at_k(ranked, [4], 3) == 1.0
    assert ndcg_at_k(ranked, [9], 3) == pytest.approx(0.5)  # 1 / log2(4)
    assert recall_at_k(ranked, [9], 2) == 0.0 and ndcg_at_k(ranked, [9], 2) == 0.0


def test_metrics_several_relevant_items():
    assert recall_at_k([1, 2, 3], [1, 3, 8], 3) == pytest.approx(2 / 3)
    expected = (1 + 1 / np.log2(4)) / (1 + 1 / np.log2(3) + 1 / np.log2(4))
    assert ndcg_at_k([1, 2, 3], [1, 3, 8], 3) == pytest.approx(expected)


def test_metrics_reject_empty_relevance():
    with pytest.raises(ValueError):
        recall_at_k([1], [], 1)


def test_ranking_skips_excluded_items():
    exclude = sparse.csr_matrix(np.array([[1, 0, 0]]))
    assert rank_items(np.array([[9.0, 1.0, 2.0]]), exclude, 3)[0].tolist() == [2, 1]


def test_itemknn_matches_hand_calculation():
    train = sparse.csr_matrix(np.array([[1, 1, 0], [1, 1, 0], [1, 0, 1]], dtype=np.float32))
    model = ItemKNN(neighbors=2).fit(train)
    scores = model.score(np.array([0]), sparse.csr_matrix(np.array([[1.0, 0, 0]])))
    assert scores[0, 1] == pytest.approx(2 / np.sqrt(6))
    assert scores[0, 2] == pytest.approx(1 / np.sqrt(3))


@pytest.mark.parametrize("model", [Popularity(), ItemKNN(10)])
def test_baselines_evaluate(data, model):
    result = evaluate(model.fit(data.train), data, "validation", [10, 20])
    assert all(0.0 <= value <= 1.0 for value in result.values())
    assert result["recall@20"] >= result["recall@10"]
