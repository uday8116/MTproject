"""M3: make simulated training patients from disease annotations.

How one simulated patient is made (simple version of what Phenomizer and
SHEPHERD do):

1. Pick a disease.
2. Keep each of its symptoms with probability = its frequency
   (unknown frequency -> 50%). Keep at least one.
3. "Imprecision": replace 30% of the kept symptoms by their parent term,
   because doctors often write a more general term.
4. "Noise": add 0-2 random symptoms that have nothing to do with the disease.
5. Excluded symptoms: pick 0-5 symptoms the disease does NOT have, from
   other diseases' annotations, and mark them as checked-and-absent.

Use annotations WITHOUT validation/test papers (see split.annotations_without)
so simulated patients never copy symptoms from evaluation papers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .load import Ontology


def simulate_patients(annotations: pd.DataFrame, onto: Ontology, diseases: list[str],
                      n: int, seed: int = 0, imprecision: float = 0.3,
                      max_noise: int = 2, max_excluded: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    positive = annotations[~annotations["negated"]]
    by_disease = {d: g for d, g in positive.groupby("disease_id")}
    diseases = [d for d in diseases if d in by_disease]
    pool = positive["hpo_id"].to_numpy()  # random terms, common ones picked more often

    rows = []
    for i in range(n):
        d = diseases[rng.integers(len(diseases))]
        g = by_disease[d]
        terms = g["hpo_id"].to_numpy()
        freq = g["frequency"].fillna(0.5).clip(0.05, 1.0).to_numpy()
        keep = terms[rng.random(len(terms)) < freq]
        if len(keep) == 0:
            keep = terms[[rng.integers(len(terms))]]
        observed = []
        for t in set(keep):
            parents = [p for p in onto.parents.get(t, []) if onto.is_phenotype(p)]
            if parents and rng.random() < imprecision:
                observed.append(parents[rng.integers(len(parents))])
            else:
                observed.append(t)

        closure = set()
        for t in terms:
            closure |= onto.ancestors(t)
        for _ in range(rng.integers(0, max_noise + 1)):
            t = pool[rng.integers(len(pool))]
            if t not in closure:
                observed.append(t)
        excluded = []
        for _ in range(rng.integers(0, max_excluded + 1)):
            t = pool[rng.integers(len(pool))]
            if t not in closure:
                excluded.append(t)
        observed = sorted(set(observed))
        rows.append({"case_id": f"SIM_{i}", "disease_id": d, "pmid": None,
                     "observed": observed, "excluded": sorted(set(excluded) - set(observed))})
    return pd.DataFrame(rows)
