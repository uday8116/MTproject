"""M7: explain the top-5 predictions, one patient symptom at a time.

For every predicted disease the explanation has four parts:

1. SUPPORTING / OPPOSING symptoms: Shapley values. The "players" are the
   patient's own recorded symptoms (not thousands of HPO ancestor features).
   A symptom's value says how much it moved the model's score for this
   disease up (+) or down (-), averaged over all orders in which the symptoms
   could be added. Values add up exactly to
       (score with all symptoms) - (score with no symptoms).
2. WHY each symptom matches: found with the HPO tree. We show which disease
   symptom it was matched to and how (same term, the disease lists a broader
   or a more specific term, or only a shared parent term).
3. UNEXPLAINED symptoms: patient symptoms the disease does not account for
   (best match is weak).
4. MISSING expected symptoms: frequent symptoms of the disease that the
   patient does not have, ranked by how much the score would rise if the
   patient did have them. Marked "checked and absent" when the doctor
   recorded the symptom as excluded.

Leave-one-paper-out: pass ``hide_reference`` (the patient's own paper) when
explaining real validation patients, exactly as in training and evaluation.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from math import factorial

import numpy as np

from .features import FEATURE_NAMES, PairFeaturizer, candidates
from .rerank import tie_aware_ranks
from .retrieve import KnowledgeBase

N_EXACT = 8              # up to this many symptoms: exact Shapley (2^8 = 256 subsets)
N_PERMUTATIONS = 100     # above that: average over this many random orders
UNEXPLAINED_RATIO = 0.5  # a symptom is "unexplained" if its best match has less than
                         # half of the symptom's own information content (a design choice)
MISSING_MIN_FREQUENCY = 0.5
MAX_MISSING_CANDIDATES = 12


# --------------------------------------------------------------------------
# Shapley values (generic, so they can be tested on toy games)
# --------------------------------------------------------------------------
def shapley_exact(value, n: int) -> np.ndarray:
    """Exact Shapley values for n players.

    value(mask) takes a bit mask of present players and returns a numpy
    vector (one number per thing being explained). Returns shape (n, m).
    """
    vals = {mask: np.asarray(value(mask), dtype=float) for mask in range(1 << n)}
    weights = [factorial(k) * factorial(n - k - 1) / factorial(n) for k in range(n)]
    m = len(vals[0])
    phi = np.zeros((n, m))
    for i in range(n):
        bit = 1 << i
        for mask in range(1 << n):
            if not mask & bit:
                phi[i] += weights[bin(mask).count("1")] * (vals[mask | bit] - vals[mask])
    return phi


def shapley_sampled(value, n: int, permutations: int, rng: np.random.Generator):
    """Shapley values estimated from random orders. Returns (phi, standard_error).

    Every random order adds the players one by one; the gain of each player
    is its marginal contribution. The average over orders estimates the
    Shapley value. Each single order already adds up exactly to
    value(all) - value(none), so the estimate keeps that property.
    """
    full = (1 << n) - 1
    base = np.asarray(value(0), dtype=float)
    top = np.asarray(value(full), dtype=float)
    marginals = np.zeros((permutations, n, len(base)))
    for p in range(permutations):
        order = rng.permutation(n)
        mask, prev = 0, base
        for i in order:
            mask |= 1 << int(i)
            cur = top if mask == full else np.asarray(value(mask), dtype=float)
            marginals[p, i] = cur - prev
            prev = cur
    phi = marginals.mean(axis=0)
    se = marginals.std(axis=0, ddof=1) / math.sqrt(permutations) if permutations > 1 else np.zeros_like(phi)
    return phi, se


# --------------------------------------------------------------------------
# Result objects
# --------------------------------------------------------------------------
@dataclass
class SymptomContribution:
    term: str
    name: str
    value: float              # Shapley value in model-score units (+ supports, - opposes)
    std_error: float          # 0 when exact
    match_kind: str           # exact | disease_broader | disease_more_specific | shared_parent | none
    matched_term: str | None  # the disease symptom it was matched to
    matched_name: str | None
    shared_term: str | None   # the most specific term both share (the HPO-tree link)
    shared_name: str | None
    match_ic: float           # information content of the shared term (higher = more specific)
    disease_frequency: float | None  # share of patients with the disease who have the matched symptom
    frequency_text: str              # the same, in words, with how many patients it rests on


@dataclass
class MissingSymptom:
    term: str
    name: str
    frequency: float           # share of patients with this disease who have it
    frequency_text: str        # the same, in words, with how many patients it rests on
    score_gain: float          # model-score change if the patient also had it
    status: str                # "checked and absent" | "not recorded"


@dataclass
class DiseaseExplanation:
    rank: int
    disease_id: str
    disease_name: str
    score: float
    score_without_symptoms: float
    method: str                # "exact" or "sampled (100 orders)"
    supporting: list[SymptomContribution] = field(default_factory=list)
    opposing: list[SymptomContribution] = field(default_factory=list)
    unexplained: list[SymptomContribution] = field(default_factory=list)
    missing: list[MissingSymptom] = field(default_factory=list)


@dataclass
class PatientExplanation:
    observed: list[str]
    excluded: list[str]
    diseases: list[DiseaseExplanation]

    def to_dict(self) -> dict:
        return asdict(self)


def frequency_words(raw: str | None, names: dict[str, str]) -> str:
    """Say where a frequency comes from, so "100%" from one patient is not mistaken for strong evidence."""
    if raw is None:
        return "frequency unknown"
    raw = str(raw).strip()
    if "/" in raw:
        a, b = raw.split("/", 1)
        return f"reported in {a} of {b} {'patient' if b.strip() == '1' else 'patients'}"
    if raw.endswith("%"):
        return f"about {raw} of patients"
    if raw in names:
        return f"described as \"{names[raw].lower()}\""
    return f"frequency {raw}"


# --------------------------------------------------------------------------
# One patient as a "game": a cache of model scores for every subset of symptoms
# --------------------------------------------------------------------------
class PatientGame:
    """Model scores of chosen diseases for any subset of one patient's symptoms.

    Subsets are bit masks over ``self.observed`` (bit i = symptom i present).
    Every explanation method and every test in Phase 6 reads its numbers from
    this one cache, so all of them use exactly the same definition of
    "the patient without these symptoms".
    """

    def __init__(self, explainer: "Explainer", observed: list[str], excluded: list[str],
                 targets: list[int], hide_reference: str | None):
        self.explainer = explainer
        self.observed = sorted(set(observed))
        self.excluded = [e for e in excluded if e not in self.observed]
        self.targets = list(targets)
        self.hide = hide_reference
        self.m = len(self.observed)
        self.full = (1 << self.m) - 1
        self.cache: dict[int, np.ndarray] = {}

    def value(self, mask: int) -> np.ndarray:
        if mask not in self.cache:
            subset = [self.observed[i] for i in range(self.m) if mask >> i & 1]
            self.cache[mask] = self.explainer._scores_for(subset, self.excluded, self.targets, self.hide)
        return self.cache[mask]

    def sub_value(self, players: list[int]):
        """Value function over a subset of the players (local bit j = players[j])."""
        def value(local_mask: int) -> np.ndarray:
            mask = 0
            for j, i in enumerate(players):
                if local_mask >> j & 1:
                    mask |= 1 << i
            return self.value(mask)
        return value

    def shapley(self, players: list[int] | None = None, exact_limit: int = N_EXACT,
                permutations: int = N_PERMUTATIONS, seed: int = 0):
        """Shapley values of the players. Returns (phi, standard_error, method)."""
        players = list(range(self.m)) if players is None else list(players)
        value = self.sub_value(players)
        n = len(players)
        if n <= exact_limit:
            return shapley_exact(value, n), np.zeros((n, len(self.targets))), "exact"
        phi, se = shapley_sampled(value, n, permutations, np.random.default_rng(seed))
        return phi, se, f"sampled from {permutations} random orders"


# --------------------------------------------------------------------------
# The explainer
# --------------------------------------------------------------------------
class Explainer:
    def __init__(self, kb: KnowledgeBase, fz: PairFeaturizer, booster, k: int = 100, seed: int = 0):
        self.kb, self.fz, self.booster, self.k, self.seed = kb, fz, booster, k, seed
        self.onto = kb.onto
        self.empty_rank = (len(kb.diseases) + 1) / 2   # "no symptoms": every disease ties in the middle

    # -- scoring -----------------------------------------------------------
    def _predict(self, rows: list[np.ndarray]) -> np.ndarray:
        x = np.vstack(rows)
        n = self.booster.num_feature() if hasattr(self.booster, "num_feature") else x.shape[1]
        return self.booster.predict(x[:, :n], num_threads=1)   # older models use only the first 14 features

    def _closure(self, terms: list[str]) -> set[str]:
        out: set[str] = set()
        for t in terms:
            out |= self.onto.ancestors(t)
        return out

    def _scores_for(self, subset: list[str], excluded: list[str], diseases: list[int],
                    hide: str | None) -> np.ndarray:
        """Model score of each chosen disease for a patient with only `subset` symptoms."""
        if not subset:
            ranks = np.full(len(diseases), self.empty_rank)
        else:
            ranks = tie_aware_ranks(self.kb.score_all(subset, hide), np.array(diseases))
        closure = self._closure(subset)
        rows = [self.fz.features(subset, excluded, self.kb.diseases[d], hide, r, closure)
                for d, r in zip(diseases, ranks)]
        return self._predict(rows)

    def top_diseases(self, observed: list[str], excluded: list[str], n: int = 5,
                     hide_reference: str | None = None) -> list[tuple[int, float]]:
        """The model's top-n diseases as (disease index, score), best first."""
        top, scores = candidates(self.kb, observed, self.k, hide_reference)
        ranks = tie_aware_ranks(scores, top)
        closure = self._closure(observed)
        rows = [self.fz.features(observed, excluded, self.kb.diseases[d], hide_reference, r, closure)
                for d, r in zip(top, ranks)]
        model_scores = self._predict(rows)
        order = np.argsort(-model_scores, kind="stable")[:n]
        return [(int(top[i]), float(model_scores[i])) for i in order]

    def game(self, observed: list[str], excluded: list[str], targets: list[int],
             hide_reference: str | None = None) -> PatientGame:
        return PatientGame(self, observed, excluded, targets, hide_reference)

    # -- HPO-tree matching -------------------------------------------------
    def describe_match(self, term: str, profile: dict[str, float | None]) -> dict:
        """Which disease symptom best explains this patient symptom, and how."""
        anc = self.onto.ancestors(term)
        best = None
        for t, freq in profile.items():
            common = [a for a in anc & self.onto.ancestors(t) if a in self.fz.ic]
            if not common:
                continue
            shared = max(common, key=lambda a: self.fz.ic[a])
            key = (self.fz.ic[shared], 0.5 if freq is None else freq)
            if best is None or key > best[0]:
                best = (key, t, shared, freq)
        if best is None:
            return dict(kind="none", matched=None, shared=None, ic=0.0, freq=None)
        _, t, shared, freq = best
        if t == term:
            kind = "exact"
        elif t in anc:
            kind = "disease_broader"          # disease lists a more general term
        elif term in self.onto.ancestors(t):
            kind = "disease_more_specific"    # disease lists a more specific term
        else:
            kind = "shared_parent"
        return dict(kind=kind, matched=t, shared=shared, ic=self.fz.ic[shared], freq=freq)

    # -- one patient -------------------------------------------------------
    def explain(self, observed: list[str], excluded: list[str] | None = None, n: int = 5,
                hide_reference: str | None = None, exact_limit: int = N_EXACT) -> PatientExplanation:
        excluded = [e for e in (excluded or []) if e not in observed]
        observed = sorted(set(observed))
        top = self.top_diseases(observed, excluded, n, hide_reference)
        game = self.game(observed, excluded, [d for d, _ in top], hide_reference)
        phi, se, method = game.shapley(exact_limit=exact_limit, seed=self.seed)
        empty = game.value(0)

        diseases = []
        for j, (d_idx, score) in enumerate(top):
            disease = self.kb.diseases[d_idx]
            profile = self.fz.profile(disease, hide_reference)
            raw = self.fz.frequency_texts(disease, hide_reference)
            contribs = []
            for i, term in enumerate(observed):
                info = self.describe_match(term, profile)
                contribs.append(SymptomContribution(
                    term=term, name=self.onto.names.get(term, term), value=float(phi[i, j]),
                    std_error=float(se[i, j]), match_kind=info["kind"],
                    matched_term=info["matched"],
                    matched_name=self.onto.names.get(info["matched"]) if info["matched"] else None,
                    shared_term=info["shared"],
                    shared_name=self.onto.names.get(info["shared"]) if info["shared"] else None,
                    match_ic=float(info["ic"]), disease_frequency=info["freq"],
                    frequency_text=(frequency_words(raw.get(info["matched"]), self.onto.names)
                                    if info["matched"] else "")))
            supporting = sorted((c for c in contribs if c.value > 0), key=lambda c: -c.value)
            opposing = sorted((c for c in contribs if c.value < 0), key=lambda c: c.value)
            unexplained = [c for c in contribs
                           if c.match_ic < UNEXPLAINED_RATIO * self.fz.ic.get(c.term, 0.0)]
            diseases.append(DiseaseExplanation(
                rank=j + 1, disease_id=disease, disease_name=self.kb.disease_names[disease],
                score=score, score_without_symptoms=float(empty[j]), method=method,
                supporting=supporting, opposing=opposing,
                unexplained=sorted(unexplained, key=lambda c: c.match_ic),
                missing=self._missing(observed, excluded, d_idx, score, hide_reference)))
        return PatientExplanation(observed=observed, excluded=excluded, diseases=diseases)

    # -- missing expected symptoms -----------------------------------------
    def _missing(self, observed: list[str], excluded: list[str], d_idx: int, score: float,
                 hide: str | None) -> list[MissingSymptom]:
        disease = self.kb.diseases[d_idx]
        profile = self.fz.profile(disease, hide)
        raw = self.fz.frequency_texts(disease, hide)
        closure = self._closure(observed)
        candidates_ = [(t, f) for t, f in profile.items()
                       if f is not None and f >= MISSING_MIN_FREQUENCY
                       and not self.fz.covered(t, observed, closure)]
        candidates_.sort(key=lambda x: (-x[1], -self.fz.ic.get(x[0], 0.0)))
        out = []
        for t, f in candidates_[:MAX_MISSING_CANDIDATES]:
            gain = float(self._scores_for(sorted(set(observed) | {t}), excluded, [d_idx], hide)[0] - score)
            absent = any(e in self.onto.ancestors(t) for e in excluded)
            out.append(MissingSymptom(term=t, name=self.onto.names.get(t, t), frequency=float(f),
                                      frequency_text=frequency_words(raw.get(t), self.onto.names),
                                      score_gain=gain,
                                      status="checked and absent" if absent else "not recorded"))
        # Phase 6 found the score-change order no better than random, so the list keeps the
        # plain order: most frequent in the disease first (score_gain stays as extra information).
        return out


# --------------------------------------------------------------------------
# Plain-English text
# --------------------------------------------------------------------------
_HOW = {
    "exact": "the disease lists this same symptom",
    "disease_broader": "the disease lists the broader symptom \"{matched}\"",
    "disease_more_specific": "the disease lists the more specific symptom \"{matched}\"",
    "shared_parent": "it shares the parent symptom \"{shared}\" with the disease symptom \"{matched}\"",
    "none": "the disease has nothing related",
}


def _how(c: SymptomContribution) -> str:
    text = _HOW[c.match_kind].format(matched=c.matched_name, shared=c.shared_name)
    if c.frequency_text and c.match_kind != "none":
        text += f" ({c.frequency_text})"
    return text


def render_text(result: PatientExplanation, names: dict[str, str], top_n: int = 5,
                correct_disease: str | None = None, max_items: int = 5) -> str:
    lines = [f"The patient has {len(result.observed)} recorded symptoms"
             + (f" and {len(result.excluded)} symptoms checked and absent." if result.excluded else ".")]
    for t in result.observed:
        lines.append(f"  - {names.get(t, t)} ({t})")
    lines.append("")
    for d in result.diseases[:top_n]:
        mark = "   <-- the correct diagnosis" if d.disease_id == correct_disease else ""
        lines.append(f"{d.rank}. {d.disease_name} ({d.disease_id})   model score {d.score:.2f}{mark}")
        lines.append(f"   Without any symptoms the score would be {d.score_without_symptoms:.2f}; "
                     f"the symptoms below add up to the difference (values are {d.method}).")
        if d.supporting:
            lines.append("   Symptoms that support it:")
            for c in d.supporting[:max_items]:
                lines.append(f"     + {c.name}  (+{c.value:.2f}): {_how(c)}")
        if d.opposing:
            lines.append("   Symptoms that pull the score down:")
            for c in d.opposing[:max_items]:
                lines.append(f"     - {c.name}  ({c.value:.2f}): {_how(c)}")
        if d.unexplained:
            lines.append("   Symptoms this disease does not explain:")
            for c in d.unexplained[:max_items]:
                lines.append(f"     ? {c.name}: {_how(c)}")
        if d.missing:
            lines.append("   Expected symptoms that are missing (most common in this disease first):")
            for s in d.missing[:max_items]:
                effect = ("the doctor checked and found it absent" if s.status == "checked and absent"
                          else "not recorded")
                lines.append(f"     * {s.name}: {s.frequency_text}; {effect}")
        lines.append("")
    return "\n".join(lines)
