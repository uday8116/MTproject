"""M2: leakage-free splits.

Two tools live here.

1. ``publication_split``: puts whole publications (not single patients) into
   train / validation / test. Patients from the same paper are similar, so a
   paper must never be on both sides.

2. ``annotations_without``: removes annotation rows that cite given
   publications. Use it so the knowledge base never contains information
   taken from the papers you test on. (Ahmed et al. 2026 and Jiang et al.
   2026 showed that skipping this step makes results look far too good.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def publication_split(cases: pd.DataFrame, train: float = 0.7, val: float = 0.1,
                      seed: int = 42) -> pd.DataFrame:
    """Return a table pmid -> split ('train', 'val' or 'test').

    Publications are shuffled with a fixed seed so the split is reproducible,
    then cut so that roughly the requested share of *cases* lands in each part.
    """
    per_pub = cases.groupby("pmid").size()
    rng = np.random.default_rng(seed)
    order = rng.permutation(per_pub.index.to_numpy())
    cumulative = per_pub.loc[order].cumsum() / per_pub.sum()
    split = np.where(cumulative <= train, "train",
                     np.where(cumulative <= train + val, "val", "test"))
    return pd.DataFrame({"pmid": order, "n_cases": per_pub.loc[order].to_numpy(),
                         "split": split})


def annotations_without(annotations: pd.DataFrame, pmids) -> pd.DataFrame:
    """Drop every annotation row whose reference is one of ``pmids``."""
    return annotations[~annotations["reference"].isin(set(pmids))].reset_index(drop=True)
