"""Accuracy metrics with bootstrap confidence intervals over papers."""
from __future__ import annotations

import numpy as np
import pandas as pd


def summary(ranks: np.ndarray) -> dict:
    ranks = np.asarray(ranks, dtype=float)
    return {"n": len(ranks), "top1": (ranks <= 1).mean(), "top5": (ranks <= 5).mean(),
            "top10": (ranks <= 10).mean(), "MRR": (1 / ranks).mean()}


def bootstrap_ci(ranks: pd.Series, papers: pd.Series, metric: str = "top1",
                 n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% interval, resampling whole papers (patients of one paper move together)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"rank": np.asarray(ranks, float), "paper": np.asarray(papers)})
    groups = [g["rank"].to_numpy() for _, g in df.groupby("paper")]
    values = []
    for _ in range(n_boot):
        pick = rng.integers(len(groups), size=len(groups))
        values.append(summary(np.concatenate([groups[i] for i in pick]))[metric])
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def paired_bootstrap_diff(ranks_a, ranks_b, papers, metric: str = "top1",
                          n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Difference A - B with a 95% interval, resampling papers for both together."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"a": np.asarray(ranks_a, float), "b": np.asarray(ranks_b, float),
                       "paper": np.asarray(papers)})
    groups = [g[["a", "b"]].to_numpy() for _, g in df.groupby("paper")]
    diffs = []
    for _ in range(n_boot):
        s = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        diffs.append(summary(s[:, 0])[metric] - summary(s[:, 1])[metric])
    point = summary(df["a"])[metric] - summary(df["b"])[metric]
    return float(point), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
