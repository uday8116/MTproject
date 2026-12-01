"""M5: readable features for one (patient, candidate disease) pair.

The Phase 3 baseline only asked one question: "are the patient's symptoms
found in the disease?" (forward match). It cannot tell apart diseases that
contain all of the patient's symptoms, so 39% of patients had tied scores.

The features below add the missing questions:

* reverse match: are the disease's own symptoms found in the patient?
* frequent-symptom coverage: does the patient have the symptoms most
  people with this disease have?
* excluded conflicts: did the doctor say a symptom is ABSENT that this
  disease usually has?

Every feature has a plain meaning, which matters later for explanations.
All features respect leave-one-paper-out: annotation rows citing the hidden
paper are ignored, exactly as in ``KnowledgeBase.score_all``.
"""
from __future__ import annotations

import math
import re

import numpy as np

from .retrieve import KnowledgeBase

UNKNOWN_FREQUENCY = 0.5   # used when phenotype.hpoa gives no frequency
FREQUENT = 0.5            # "frequent" = seen in at least half of patients
VERY_FREQUENT = 0.8

_FRACTION = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")


def shrink_fraction(freq: float | None, raw) -> float | None:
    """Pull a "k of n patients" frequency toward 50%, more when n is small.

    (k + 0.5) / (n + 1): "1/1" becomes 0.75 instead of 1.0, "6/6" becomes 0.93,
    "30/60" stays 0.50. Frequencies that are not fractions are returned unchanged.
    """
    m = _FRACTION.match(raw) if isinstance(raw, str) else None
    if not m or int(m.group(2)) == 0:
        return freq
    return (int(m.group(1)) + 0.5) / (int(m.group(2)) + 1)


FEATURE_NAMES = [
    "fwd_ic",               # mean best-match IC, patient -> disease (Phase 3 score)
    "rev_ic",               # frequency-weighted mean best-match IC, disease -> patient
    "sym_ic",               # average of the two directions
    "retrieval_rank_log",   # log(1 + rank in the Phase 3 retrieval)
    "frac_exact",           # share of patient terms annotated exactly for the disease
    "frac_well_matched",    # share of patient terms matched at >= 80% of their own IC
    "max_match_ic",         # best single symptom match
    "min_match_ic",         # worst single symptom match
    "coverage_frequent",    # share of the disease's frequent (>= 50%) symptoms the patient has
    "n_missing_very_frequent",  # disease symptoms seen in >= 80% of patients but not in this one
    "excluded_conflict_n",       # patient's excluded symptoms the disease has
    "excluded_conflict_weight",  # same, weighted by how frequent they are in the disease
    "n_patient_terms",
    "n_excluded_terms",
]


# Phase 8 (accuracy) features. Only produced when PairFeaturizer(extra=True).
EXTRA_FEATURE_NAMES = [
    "log_profile_size",      # log(1 + number of symptoms the disease lists)
    "weighted_coverage",     # share of the disease's symptoms (weighted by frequency) the patient has
    "covered_fraction",      # share of the disease's symptoms the patient has (unweighted)
    "log_prior_cases",       # log(1 + patients with this disease in the TRAINING papers, own paper left out)
]


class PairFeaturizer:
    """Computes FEATURE_NAMES for (patient, disease) pairs."""

    def __init__(self, kb: KnowledgeBase, fix_zero: bool = False, shrink: bool = False,
                 extra: bool = False, prior: dict[str, dict[str, int]] | None = None):
        """fix_zero: ignore annotation rows with frequency 0 (e.g. "0/15"): the symptom was
        NOT seen. shrink: pull small-sample fractions toward 50% (see shrink_fraction).
        Both default to off, which is exactly the Phase 4 behaviour."""
        self.kb = kb
        self.fix_zero, self.shrink = fix_zero, shrink
        # extra=True adds EXTRA_FEATURE_NAMES after the 14 Phase 4 features.
        # prior: disease -> {paper id -> number of patients}, from TRAINING papers only.
        self.extra, self.prior = extra, prior or {}
        self.prior_total = {d: sum(v.values()) for d, v in self.prior.items()}
        self.onto = kb.onto
        self.ic = {t: float(kb.ic[i]) for t, i in kb.term_index.items()}
        # disease -> list of (term, frequency or None, reference)
        self.rows: dict[str, list[tuple[str, float | None, str]]] = {}
        freq_col = "frequency" if "frequency" in kb.annotations else None
        self.raw_rows: dict[str, list[str | None]] = {}
        for d, g in kb.annotations.groupby("disease_id"):
            freqs = g[freq_col].tolist() if freq_col else [None] * len(g)
            raw = g["frequency_raw"].tolist() if "frequency_raw" in g else [None] * len(g)
            raw = [None if isinstance(x, float) and math.isnan(x) else x for x in raw]
            rows = []
            for t, f, r, x in zip(g["hpo_id"], freqs, g["reference"], raw):
                f = None if f is None or (isinstance(f, float) and math.isnan(f)) else float(f)
                if fix_zero and f is not None and f == 0.0:
                    continue
                if shrink and f is not None:
                    f = shrink_fraction(f, x)
                rows.append((t, f, r, x))
            self.rows[d] = [(t, f, r) for t, f, r, _ in rows]
            self.raw_rows[d] = [x for *_, x in rows]

    # ------------------------------------------------------------------
    def profile(self, disease: str, hide_reference: str | None = None) -> dict[str, float | None]:
        """Disease symptoms -> frequency (highest if listed twice), minus hidden rows."""
        out: dict[str, float | None] = {}
        for term, freq, ref in self.rows.get(disease, []):
            if hide_reference is not None and ref == hide_reference:
                continue
            old = out.get(term)
            if term not in out or (freq is not None and (old is None or freq > old)):
                out[term] = freq
        return out

    def frequency_texts(self, disease: str, hide_reference: str | None = None) -> dict[str, str | None]:
        """Original frequency text (e.g. "3/7", "25%", "HP:0040281") of the row profile() uses."""
        out: dict[str, str | None] = {}
        best: dict[str, float | None] = {}
        for (term, freq, ref), raw in zip(self.rows.get(disease, []), self.raw_rows.get(disease, [])):
            if hide_reference is not None and ref == hide_reference:
                continue
            old = best.get(term)
            if term not in best or (freq is not None and (old is None or freq > old)):
                best[term], out[term] = freq, raw
        return out

    def _closure(self, terms) -> set[str]:
        s: set[str] = set()
        for t in terms:
            s |= self.onto.ancestors(t)
        return s

    def _best_match(self, term: str, other_closure: set[str]) -> float:
        return max((self.ic.get(a, 0.0) for a in self.onto.ancestors(term) if a in other_closure),
                   default=0.0)

    def covered(self, term: str, observed: list[str], p_closure: set[str]) -> bool:
        """Does the patient already have this disease symptom?

        Yes when the patient has the term itself, a more specific term below it
        (the term is then in the patient's ancestor set), or its direct parent.
        """
        if term in p_closure:
            return True
        return any(p in observed for p in self.onto.parents.get(term, []))

    # ------------------------------------------------------------------
    def _base_features(self, observed: list[str], excluded: list[str], disease: str,
                 hide_reference: str | None = None, retrieval_rank: float = 1.0,
                 patient_closure: set[str] | None = None) -> np.ndarray:
        prof = self.profile(disease, hide_reference)
        n_obs = len(observed)
        if not prof or not n_obs:
            v = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
            v[FEATURE_NAMES.index("retrieval_rank_log")] = math.log1p(retrieval_rank)
            v[FEATURE_NAMES.index("n_patient_terms")] = n_obs
            v[FEATURE_NAMES.index("n_excluded_terms")] = len(excluded)
            v[FEATURE_NAMES.index("coverage_frequent")] = np.nan
            return v

        d_closure = self._closure(prof)
        p_closure = patient_closure if patient_closure is not None else self._closure(observed)

        # forward: each patient symptom vs the disease
        fwd = [self._best_match(t, d_closure) for t in observed]
        own = [self.ic.get(t, 0.0) for t in observed]
        frac_well = np.mean([f >= 0.8 * o if o > 0 else True for f, o in zip(fwd, own)])

        # reverse: each disease symptom vs the patient, weighted by frequency
        num = den = 0.0
        for term, freq in prof.items():
            w = UNKNOWN_FREQUENCY if freq is None else max(freq, 0.01)
            num += w * self._best_match(term, p_closure)
            den += w
        rev = num / den

        # coverage of frequent disease symptoms
        def covered(term: str) -> bool:
            return self.covered(term, observed, p_closure)

        frequent = [t for t, f in prof.items() if f is not None and f >= FREQUENT]
        coverage = (np.mean([covered(t) for t in frequent]) if frequent else np.nan)
        missing_vf = sum(1 for t, f in prof.items()
                         if f is not None and f >= VERY_FREQUENT and not covered(t))

        # conflicts: excluded symptom that the disease has (exactly or more specifically)
        conflict_n, conflict_w = 0, 0.0
        for e in excluded:
            hits = [f for t, f in prof.items() if e in self.onto.ancestors(t)]
            if hits:
                conflict_n += 1
                conflict_w += max(UNKNOWN_FREQUENCY if f is None else f for f in hits)

        fwd_ic = float(np.mean(fwd))
        return np.array([
            fwd_ic, rev, (fwd_ic + rev) / 2, math.log1p(retrieval_rank),
            sum(t in prof for t in observed) / n_obs, frac_well,
            max(fwd), min(fwd), coverage, missing_vf,
            conflict_n, conflict_w, n_obs, len(excluded),
        ], dtype=np.float32)



def _features_with_extra(self, observed, excluded, disease, hide_reference=None, retrieval_rank=1.0,
                         patient_closure=None) -> np.ndarray:
    base = self._base_features(observed, excluded, disease, hide_reference, retrieval_rank, patient_closure)
    if not self.extra:
        return base
    prior = self.prior_total.get(disease, 0) - (self.prior.get(disease, {}).get(hide_reference, 0)
                                                  if hide_reference is not None else 0)
    prof = self.profile(disease, hide_reference)
    if not prof or not observed:
        return np.concatenate([base, np.array([math.log1p(len(prof)), 0.0, 0.0, math.log1p(prior)], dtype=np.float32)])
    closure = patient_closure if patient_closure is not None else self._closure(observed)
    num = den = 0.0
    n_cov = 0
    for term, freq in prof.items():
        w = UNKNOWN_FREQUENCY if freq is None else max(freq, 0.01)
        den += w
        if self.covered(term, observed, closure):
            num += w
            n_cov += 1
    return np.concatenate([base, np.array([math.log1p(len(prof)), num / den, n_cov / len(prof),
                                           math.log1p(prior)], dtype=np.float32)])


PairFeaturizer.features = _features_with_extra


def candidates(kb: KnowledgeBase, observed: list[str], k: int,
               hide_reference: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Top-k disease indices by the Phase 3 forward score, and all scores."""
    scores = kb.score_all(observed, hide_reference)
    k = min(k, len(scores))
    top = np.arange(len(scores)) if k == len(scores) else np.argpartition(-scores, k)[:k]
    top = top[np.argsort(-scores[top], kind="stable")]
    return top, scores
