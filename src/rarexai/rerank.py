"""M6: two rankers that re-order the top-K candidates from M4.

1. ``SymptomMatchRanker`` (no learning): a fixed formula over the M5
   features. Its two weights are chosen on TRAIN-split patients only.
       score = a * forward + (1 - a) * reverse - b * excluded_conflict_weight
2. ``LightGBMRanker`` (machine learning): LightGBM LambdaRank learns how to
   combine all M5 features to put the correct disease on top.

Both only re-order the K candidates. If the correct disease is not among
them, it keeps its Phase 3 rank (which is always worse than K).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FEATURE_NAMES, PairFeaturizer, candidates
from .retrieve import KnowledgeBase


def tie_aware_ranks(scores: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Average-tie rank (1 = best) of scores[idx] among all scores."""
    s = np.sort(scores)
    greater = len(s) - np.searchsorted(s, scores[idx], side="right")
    equal = np.searchsorted(s, scores[idx], side="right") - np.searchsorted(s, scores[idx], side="left")
    return 1 + greater + (equal - 1) / 2


def build_pairs(cases: pd.DataFrame, kb: KnowledgeBase, fz: PairFeaturizer, k: int = 100,
                lopo: bool = True) -> pd.DataFrame:
    """One row per (case, candidate disease) with all features.

    Columns: case_id, disease_id, label (1 = correct), base_rank (Phase 3
    rank of the correct disease for this case), plus FEATURE_NAMES.
    With lopo=True each case's own paper is hidden (real cases only).
    """
    out = []
    for row in cases.itertuples():
        hide = row.pmid if (lopo and isinstance(row.pmid, str)) else None
        top, scores = candidates(kb, row.observed, k, hide)
        true_idx = kb.disease_index[row.disease_id]
        base_rank = float(tie_aware_ranks(scores, np.array([true_idx]))[0])
        cand_ranks = tie_aware_ranks(scores, top)
        p_closure = set()
        for t in row.observed:
            p_closure |= kb.onto.ancestors(t)
        for idx, r in zip(top, cand_ranks):
            d = kb.diseases[idx]
            f = fz.features(row.observed, row.excluded, d, hide, r, p_closure)
            out.append((row.case_id, d, int(idx == true_idx), base_rank, *f))
    return pd.DataFrame(out, columns=["case_id", "disease_id", "label", "base_rank", *FEATURE_NAMES])


def ranks_from_scores(pairs: pd.DataFrame, score: np.ndarray) -> pd.Series:
    """Rank of the correct disease per case after re-ordering by `score`.

    Ties share their average rank. Cases whose correct disease is not among
    the candidates keep their Phase 3 rank.
    """
    df = pairs[["case_id", "label", "base_rank"]].assign(s=score)
    result = {}
    for case_id, g in df.groupby("case_id", sort=False):
        pos = g[g.label == 1]
        if pos.empty:
            result[case_id] = g["base_rank"].iloc[0]
            continue
        s_true = pos["s"].iloc[0]
        result[case_id] = 1 + (g.s > s_true).sum() + ((g.s == s_true).sum() - 1) / 2
    return pd.Series(result, name="rank")


class SymptomMatchRanker:
    def __init__(self, a: float = 0.5, b: float = 0.0):
        self.a, self.b = a, b

    def score(self, pairs: pd.DataFrame) -> np.ndarray:
        return (self.a * pairs["fwd_ic"] + (1 - self.a) * pairs["rev_ic"]
                - self.b * pairs["excluded_conflict_weight"]).to_numpy()

    @classmethod
    def tune(cls, pairs: pd.DataFrame, a_grid=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
             b_grid=(0.0, 0.25, 0.5, 1.0, 2.0)) -> tuple["SymptomMatchRanker", pd.DataFrame]:
        """Pick (a, b) with the best mean reciprocal rank on the given pairs."""
        rows = []
        for a in a_grid:
            for b in b_grid:
                r = ranks_from_scores(pairs, cls(a, b).score(pairs))
                rows.append({"a": a, "b": b, "MRR": (1 / r).mean(), "top1": (r <= 1).mean()})
        grid = pd.DataFrame(rows)
        best = grid.sort_values(["MRR", "top1"], ascending=False).iloc[0]
        return cls(float(best.a), float(best.b)), grid


class LightGBMRanker:
    def __init__(self, seed: int = 0, **params):
        import lightgbm as lgb
        self.params = dict(objective="lambdarank", n_estimators=600, learning_rate=0.05,
                           num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, random_state=seed, verbose=-1,
                           lambdarank_truncation_level=20)
        self.params.update(params)
        self.model = lgb.LGBMRanker(**self.params)

    @staticmethod
    def _groups(pairs: pd.DataFrame) -> np.ndarray:
        # pairs of one case are contiguous (build_pairs writes them that way)
        return pairs.groupby("case_id", sort=False).size().to_numpy()

    @staticmethod
    def _with_positive(pairs: pd.DataFrame) -> pd.DataFrame:
        keep = pairs.groupby("case_id", sort=False)["label"].transform("max") == 1
        return pairs[keep]

    def fit(self, train: pd.DataFrame, early_stop: pd.DataFrame | None = None):
        import lightgbm as lgb
        train = self._with_positive(train)
        kwargs = {}
        if early_stop is not None:
            es = self._with_positive(early_stop)
            kwargs = dict(eval_set=[(es[FEATURE_NAMES], es["label"])],
                          eval_group=[self._groups(es)], eval_at=[1, 5],
                          callbacks=[lgb.early_stopping(50, verbose=False)])
        self.model.fit(train[FEATURE_NAMES], train["label"], group=self._groups(train), **kwargs)
        return self

    def score(self, pairs: pd.DataFrame) -> np.ndarray:
        return self.model.predict(pairs[FEATURE_NAMES])

    def importance(self) -> pd.DataFrame:
        gain = self.model.booster_.feature_importance(importance_type="gain")
        return (pd.DataFrame({"feature": FEATURE_NAMES, "gain": gain})
                .assign(share=lambda d: d.gain / d.gain.sum())
                .sort_values("gain", ascending=False))


class EnsembleBooster:
    """Average of several LightGBM boosters. Has the same predict() as one booster, so the
    explanation code (Shapley over the model score) works unchanged and still adds up."""

    def __init__(self, boosters):
        self.boosters = list(boosters)

    def num_feature(self) -> int:
        return self.boosters[0].num_feature()

    def predict(self, x, num_threads: int = 1, **kw) -> np.ndarray:
        return np.mean([b.predict(x, num_threads=num_threads, **kw) for b in self.boosters], axis=0)

    def save(self, folder) -> None:
        from pathlib import Path
        Path(folder).mkdir(parents=True, exist_ok=True)
        for i, b in enumerate(self.boosters):
            b.save_model(str(Path(folder) / f"model_{i}.txt"))

    @classmethod
    def load(cls, folder) -> "EnsembleBooster":
        import lightgbm as lgb
        from pathlib import Path
        return cls([lgb.Booster(model_file=str(p)) for p in sorted(Path(folder).glob("model_*.txt"))])
