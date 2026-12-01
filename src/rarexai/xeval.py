"""M8: measuring the quality of explanations (Phase 6).

Every number here is computed on the model's top-ranked disease for a patient
and uses the same "patient without these symptoms" definition as the Shapley
explanation (``PatientGame``). That makes the tests fair between methods but
also means the deletion/insertion tests are partly circular for Shapley and
its relatives: they are built from the same model queries. Read the results
with that in mind (see docs/phase6-explanation-evaluation.md).

Methods that give one number per patient symptom (for the chosen disease):

  shapley    our explanation (exact up to 8 symptoms, else 100 random orders)
  occlusion  score with all symptoms minus score without this one symptom
  solo       score with only this symptom minus score with no symptoms
  ic         how rare the symptom is (information content); ignores the model
  match_ic   how well the disease's own symptoms match it (similarity
             breakdown); ignores the model
  random     a random order (averaged over many random orders)
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from .explain import UNEXPLAINED_RATIO, Explainer, PatientGame
from .rerank import tie_aware_ranks

METHODS = ["shapley", "occlusion", "solo", "ic", "match_ic"]
N_RANDOM_ORDERS = 20
KS = (1, 2, 3)
MISSING_POOL = 40      # most frequent uncovered disease symptoms considered for the missing-symptom test


def _bits(players, idx) -> int:
    m = 0
    for i in idx:
        m |= 1 << players[i]
    return m


def attributions(game: PatientGame, explainer: Explainer, profile: dict, players: list[int],
                 seed: int = 0) -> dict[str, np.ndarray]:
    """One number per player, for each method (single target disease = column 0)."""
    v = lambda mask: float(game.value(mask)[0])  # noqa: E731
    P = _bits(players, range(len(players)))
    v0 = v(0)
    phi, _, _ = game.shapley(players, seed=seed)
    terms = [game.observed[i] for i in players]
    return {
        "shapley": phi[:, 0],
        "occlusion": np.array([v(P) - v(P & ~(1 << i)) for i in players]),
        "solo": np.array([v(1 << i) - v0 for i in players]),
        "ic": np.array([explainer.fz.ic.get(t, 0.0) for t in terms]),
        "match_ic": np.array([explainer.describe_match(t, profile)["ic"] for t in terms]),
    }


def order_of(attr: np.ndarray, tiebreak: np.ndarray) -> np.ndarray:
    """Local indices, best first; ties broken by a fixed random order."""
    return np.lexsort((tiebreak, -np.asarray(attr, float)))


def _safe_spearman(a, b) -> float:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(spearmanr(a, b)[0])


def evaluate_patient(explainer: Explainer, observed: list[str], excluded: list[str],
                     hide: str | None, true_disease: str | None, seed: int = 0) -> dict:
    """All Phase 6 numbers for one patient (needs at least 4 symptoms)."""
    rng = np.random.default_rng(seed)
    excluded = [e for e in excluded if e not in observed]
    observed = sorted(set(observed))
    top = explainer.top_diseases(observed, excluded, 1, hide)
    d_idx, score = top[0]
    disease = explainer.kb.diseases[d_idx]
    game = explainer.game(observed, excluded, [d_idx], hide)
    m = game.m
    players = list(range(m))
    profile = explainer.fz.profile(disease, hide)
    v = lambda mask: float(game.value(mask)[0])  # noqa: E731
    full, v_full, v_empty = game.full, v(game.full), v(0)
    tiebreak = rng.permutation(m)

    attrs = attributions(game, explainer, profile, players, seed=explainer.seed)
    orders = {k: order_of(a, tiebreak) for k, a in attrs.items()}
    rand_orders = [rng.permutation(m) for _ in range(N_RANDOM_ORDERS)]
    orders_all = {**orders, "random": None}

    explained = np.array([explainer.describe_match(t, profile)["ic"] >=
                          UNEXPLAINED_RATIO * explainer.fz.ic.get(t, 0.0) for t in observed])

    row = {"n_symptoms": m, "top_disease": disease, "top_score": score,
           "top_correct": int(disease == true_disease), "score_range": v_full - v_empty,
           "method_exact": int(m <= 8)}

    def curve(order, k):
        drop = v_full - v(full & ~_bits(players, order[:k]))
        gain = v(_bits(players, order[:k])) - v_empty
        return drop, gain

    for name, order in orders_all.items():
        for k in KS:
            if order is None:
                vals = np.array([curve(o, k) for o in rand_orders])
                drop, gain = vals.mean(axis=0)
                share = explained[np.concatenate([o[:k] for o in rand_orders])].mean()
            else:
                drop, gain = curve(order, k)
                share = explained[order[:k]].mean()
            row[f"{name}__del{k}"] = drop
            row[f"{name}__ins{k}"] = gain
            row[f"{name}__plaus{k}"] = float(share)

    # does removing the most "opposing" symptom raise the score?
    single = np.array([v(full & ~(1 << i)) - v_full for i in players])      # change when removing symptom i
    row["opp_applicable"] = int(attrs["shapley"].min() < 0)
    if row["opp_applicable"]:
        i = int(np.argmin(attrs["shapley"]))
        row["opp_shapley_rise"] = int(single[i] > 0)
        row["opp_random_rise"] = float((single > 0).mean())
        row["opp_shapley_change"] = float(single[i])

    # stability 1: other random orders (only matters when sampling is used)
    if m > 8:
        phi2, _, _ = game.shapley(players, seed=explainer.seed + 1)
        row["seed_spearman"] = _safe_spearman(attrs["shapley"], phi2[:, 0])
        row["seed_same_top"] = int(np.argmax(attrs["shapley"]) == np.argmax(phi2[:, 0]))

    # stability 2: drop one random symptom and explain the rest again
    j = int(rng.integers(m))
    rest = [i for i in players if i != j]
    attrs2 = attributions(game, explainer, profile, rest, seed=explainer.seed)
    tb2 = tiebreak[rest]
    for name in METHODS:
        a, b = attrs[name][rest], attrs2[name]
        row[f"{name}__pert_spearman"] = _safe_spearman(a, b)
        if int(np.argmax(attrs[name])) != j:   # top symptom itself was not removed
            row[f"{name}__pert_same_top"] = int(order_of(a, tb2)[0] == order_of(b, tb2)[0])

    return row


def feature_row(explainer: Explainer, observed, excluded, d_idx: int, hide) -> np.ndarray:
    scores = explainer.kb.score_all(observed, hide)
    r = tie_aware_ranks(scores, np.array([d_idx]))[0]
    return explainer.fz.features(observed, excluded, explainer.kb.diseases[d_idx], hide, r,
                                 explainer._closure(observed))


def missing_symptom_test(explainer: Explainer, observed: list[str], excluded: list[str],
                         hide: str | None, true_disease: str, seed: int = 0) -> dict | None:
    """Do the 'missing expected symptom' suggestions point at symptoms the doctor ruled out?

    Uses the CORRECT disease. The doctor-excluded terms are hidden from the model
    here (so they cannot leak into the suggestions) and used only as the answer key.
    Candidates: the disease's symptoms reported in >= half of its patients that the
    patient does not have. Rankings compared: model score gain, plain frequency,
    random. Returns None when the test cannot be run for this patient.
    """
    if not excluded or true_disease not in explainer.kb.disease_index:
        return None
    d_idx = explainer.kb.disease_index[true_disease]
    profile = explainer.fz.profile(true_disease, hide)
    closure = explainer._closure(observed)
    cands = [(t, f) for t, f in profile.items()
             if f is not None and f >= 0.5 and not explainer.fz.covered(t, observed, closure)]
    cands.sort(key=lambda x: (-x[1], -explainer.fz.ic.get(x[0], 0.0)))
    cands = cands[:MISSING_POOL]
    hits = np.array([any(e in explainer.onto.ancestors(t) for e in excluded) for t, _ in cands])
    if len(cands) < 6 or hits.sum() == 0:
        return None
    base = explainer._scores_for(sorted(observed), [], [d_idx], hide)[0]
    gain = np.array([explainer._scores_for(sorted(set(observed) | {t}), [], [d_idx], hide)[0] - base
                     for t, _ in cands])
    n, h = len(cands), int(hits.sum())
    from math import comb
    return {"pool": n, "hits": h,
            "p5_gain": float(hits[np.argsort(-gain, kind="stable")[:5]].mean()),
            "p5_frequency": float(hits[:5].mean()),                       # pool is already in frequency order
            "p5_random": h / n,
            "hit5_gain": int(hits[np.argsort(-gain, kind="stable")[:5]].any()),
            "hit5_frequency": int(hits[:5].any()),
            "hit5_random": 1 - comb(n - h, 5) / comb(n, 5)}
