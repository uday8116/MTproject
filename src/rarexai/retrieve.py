"""M4: rank all diseases for a patient by information-content (IC) similarity.

Idea in simple words
--------------------
* A term's IC is high when few diseases have it (it is specific), low when
  many diseases have it (it is general). IC = -log(share of diseases).
* For each patient symptom, find the most specific term it shares with the
  disease (the shared ancestor with the highest IC). That is how well this
  one symptom matches the disease.
* Average those values over the patient's symptoms. Higher = better match.

This is the "Phenomizer-style" baseline (Kohler et al., 2009), written so it
is fast: about 4 milliseconds per patient for all ~12,900 diseases.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from scipy import sparse

from .load import Ontology


class KnowledgeBase:
    """Disease profiles built from the (positive) annotation rows."""

    def __init__(self, annotations: pd.DataFrame, onto: Ontology):
        self.onto = onto
        positive = annotations[~annotations["negated"]]
        self.annotations = positive
        self.terms = onto.phenotype_terms()
        self.term_index = {t: i for i, t in enumerate(self.terms)}
        self.diseases = sorted(positive["disease_id"].unique())
        self.disease_index = {d: i for i, d in enumerate(self.diseases)}
        self.disease_names = (positive.drop_duplicates("disease_id")
                              .set_index("disease_id")["disease_name"].to_dict())

        # closure[d, a] = 1 if disease d has term a or any term below a
        self._groups = {d: g[["hpo_id", "reference"]] for d, g in positive.groupby("disease_id")}
        rows, cols = [], []
        for disease, group in self._groups.items():
            for a in self._closure(group["hpo_id"]):
                rows.append(self.disease_index[disease])
                cols.append(a)
        self.closure = sparse.csc_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(len(self.diseases), len(self.terms)))

        # IC from how many diseases each term (or a child of it) is used for
        n_diseases = len(self.diseases)
        counts = np.asarray(self.closure.sum(axis=0)).ravel()
        self.ic = (-np.log((counts + 1) / (n_diseases + 1))).astype(np.float32)

        # which diseases cite which publication (used by leave-one-paper-out)
        self._by_reference = positive.groupby("reference")["disease_id"].unique().to_dict()

    # ------------------------------------------------------------------
    def _closure(self, hpo_ids: Iterable[str]) -> set[int]:
        out: set[int] = set()
        for t in hpo_ids:
            out |= {self.term_index[a] for a in self.onto.ancestors(t) if a in self.term_index}
        return out

    def _ancestor_idx(self, term: str) -> np.ndarray:
        return np.fromiter((self.term_index[a] for a in self.onto.ancestors(term)
                            if a in self.term_index), dtype=np.int64)

    # ------------------------------------------------------------------
    def score_all(self, patient_terms: list[str],
                  hide_reference: str | None = None) -> np.ndarray:
        """Similarity of the patient to every disease (array in self.diseases order).

        hide_reference: a publication ID (e.g. "PMID:123"). Annotation rows
        citing it are ignored for every disease, as if HPO had never read
        that paper. This is the leave-one-publication-out (LOPO) setting.
        """
        patient_terms = [t for t in patient_terms if t in self.term_index]
        scores = np.zeros(len(self.diseases), dtype=np.float32)
        if not patient_terms:
            return scores
        anc = [self._ancestor_idx(t) for t in patient_terms]
        for a in anc:
            block = self.closure[:, a].toarray() * self.ic[a]
            scores += block.max(axis=1)
        scores /= len(patient_terms)

        if hide_reference:
            for disease in self._by_reference.get(hide_reference, []):
                group = self._groups[disease]
                rows = group[group["reference"] != hide_reference]
                kept = self._closure(rows["hpo_id"])
                if not kept:
                    scores[self.disease_index[disease]] = 0.0  # nothing left to match
                    continue
                total = sum(max((self.ic[i] for i in a if i in kept), default=0.0) for a in anc)
                scores[self.disease_index[disease]] = total / len(patient_terms)
        return scores

    def disease_loses_all_annotations(self, disease: str, reference: str) -> bool:
        rows = self._groups.get(disease)
        if rows is None:
            return False
        return bool(len(rows)) and bool((rows["reference"] == reference).all())

    def top_k(self, patient_terms: list[str], k: int = 5,
              hide_reference: str | None = None) -> pd.DataFrame:
        scores = self.score_all(patient_terms, hide_reference)
        best = np.argsort(-scores)[:k]
        return pd.DataFrame({
            "rank": np.arange(1, len(best) + 1),
            "disease_id": [self.diseases[i] for i in best],
            "disease_name": [self.disease_names[self.diseases[i]] for i in best],
            "score": scores[best].round(4),
        })


def rank_of(scores: np.ndarray, true_index: int) -> float:
    """Rank of the correct disease (1 = best). Ties share the average rank."""
    true_score = scores[true_index]
    greater = int((scores > true_score).sum())
    ties = int((scores == true_score).sum()) - 1
    return 1 + greater + ties / 2
