"""Recommend movies to one user."""

import numpy as np

from recsys.data.dataset import ProcessedData
from recsys.evaluation.evaluator import rank_items


def recommend_for_user(model, user_id: int, data: ProcessedData, k: int = 10) -> list[dict]:
    """Return up to k movies that are not among the user's positive interactions."""
    matches = np.flatnonzero(data.user_ids == user_id)
    if not len(matches):
        raise ValueError(f"User {user_id} is not in the processed data")
    user = matches
    scores = model.score(user, data.train[user])
    seen = data.train[user] + data.validation[user] + data.test[user]
    titles = data.movies.set_index("item_id")["title"]
    return [
        {
            "item_id": int(data.item_ids[item]),
            "title": titles.get(int(data.item_ids[item]), "unknown"),
            "score": float(scores[0, item]),
        }
        for item in rank_items(scores, seen, k)[0]
    ]
