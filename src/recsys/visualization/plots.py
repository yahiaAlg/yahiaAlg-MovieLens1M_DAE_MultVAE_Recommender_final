"""Figures drawn from saved histories and result tables.

`Figure` is used directly, so no display or pyplot backend is needed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure


def _save(figure: Figure, path: str | Path) -> Path:
    """Write a figure to disk and return its path."""
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    return Path(path)


def _lines(axis, histories: dict[str, pd.DataFrame], column: str, title: str) -> None:
    """One line per run of `column` against the epoch."""
    for label, history in histories.items():
        axis.plot(history["epoch"], history[column], label=label)
    axis.set(xlabel="epoch", title=title)
    axis.legend(fontsize=8)


def plot_learning_curves(histories: dict[str, pd.DataFrame], key: str, path: str | Path) -> Path:
    """Validation metric per epoch for each trained model."""
    figure = Figure(figsize=(7, 4))
    _lines(figure.subplots(), histories, key, f"validation {key}")
    return _save(figure, path)


def plot_beta_study(histories: dict[str, pd.DataFrame], key: str, path: str | Path) -> Path:
    """Beta, KL divergence and validation metric per epoch for each schedule."""
    figure = Figure(figsize=(14, 4))
    for axis, column, title in zip(
        figure.subplots(1, 3), ("beta", "kl", key), ("beta", "KL divergence", f"validation {key}")
    ):
        _lines(axis, histories, column, title)
    return _save(figure, path)


def plot_comparison(table: pd.DataFrame, k_values: list[int], path: str | Path) -> Path:
    """Grouped bars of Recall@K and nDCG@K, one group per K."""
    figure = Figure(figsize=(12, 4))
    positions = np.arange(len(k_values))
    width = 0.8 / len(table)
    for axis, metric in zip(figure.subplots(1, 2), ("recall", "ndcg")):
        for index, row in enumerate(table.to_dict("records")):
            values = [row[f"{metric}@{k}"] for k in k_values]
            axis.bar(positions + index * width, values, width, label=row["model"])
        axis.set_xticks(positions + width * (len(table) - 1) / 2, [f"K={k}" for k in k_values])
        axis.set_title(f"{metric}@K ({table['split'].iloc[0]})")
    figure.axes[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return _save(figure, path)
