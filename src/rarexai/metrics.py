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


def bootstrap_mean(values, papers, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of per-patient values with a 95% interval, resampling whole papers.

    NaN values (a metric that does not apply to a patient) are skipped.
    Returns (mean, low, high).
    """
    df = pd.DataFrame({"v": np.asarray(values, float), "paper": np.asarray(papers)}).dropna()
    if df.empty:
        return float("nan"), float("nan"), float("nan")
    per = df.groupby("paper")["v"].agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        s = per[rng.integers(len(per), size=len(per))].sum(axis=0)
        means.append(s[0] / s[1])
    return float(df["v"].mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_mean_diff(a, b, papers, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (a - b) per patient with a 95% interval, resampling papers."""
    return bootstrap_mean(np.asarray(a, float) - np.asarray(b, float), papers, n_boot, seed)
