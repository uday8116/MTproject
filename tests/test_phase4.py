"""Phase 4 tests: features, rankers, simulator. Run with:  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_core import make  # noqa: E402  (tiny hand-made ontology)

from rarexai.features import FEATURE_NAMES, PairFeaturizer  # noqa: E402
from rarexai.rerank import (SymptomMatchRanker, build_pairs, ranks_from_scores,  # noqa: E402
                            tie_aware_ranks)
from rarexai.retrieve import KnowledgeBase  # noqa: E402
from rarexai.simulate import simulate_patients  # noqa: E402


def setup(tmp_path):
    onto, ann = make(tmp_path)
    kb = KnowledgeBase(ann, onto)
    return onto, ann, kb, PairFeaturizer(kb)


def f(vec, name):
    return vec[FEATURE_NAMES.index(name)]


def test_two_way_features(tmp_path):
    _, _, kb, fz = setup(tmp_path)
    # OMIM:1 has Seizure (very frequent) + Delay (3/4). Patient has only Seizure.
    v = fz.features(["HP:0000003"], [], "OMIM:1")
    assert f(v, "frac_exact") == 1.0            # the patient's symptom is listed for OMIM:1
    both = fz.features(["HP:0000003", "HP:0000004"], [], "OMIM:1")
    assert f(v, "rev_ic") < f(both, "rev_ic")  # reverse match rises when Delay is also present
    assert f(v, "coverage_frequent") == 0.5    # 1 of 2 frequent symptoms present
    assert f(v, "n_missing_very_frequent") == 0  # Delay is 75%, below the 80% cut


def test_excluded_conflict_and_hiding(tmp_path):
    _, _, kb, fz = setup(tmp_path)
    v = fz.features(["HP:0000004"], ["HP:0000003"], "OMIM:1")
    assert f(v, "excluded_conflict_n") == 1
    assert f(v, "excluded_conflict_weight") == pytest.approx(0.895)
    # hiding PMID:111 removes the Seizure row of OMIM:1, so no conflict is left
    v2 = fz.features(["HP:0000004"], ["HP:0000003"], "OMIM:1", hide_reference="PMID:111")
    assert f(v2, "excluded_conflict_n") == 0
    # OMIM:3 has nothing left after hiding -> all-zero match features
    v3 = fz.features(["HP:0000003"], [], "OMIM:3", hide_reference="PMID:111")
    assert f(v3, "fwd_ic") == 0


def test_tie_aware_ranks():
    s = np.array([3.0, 2.0, 2.0, 1.0])
    assert list(tie_aware_ranks(s, np.array([0, 1, 3]))) == [1, 2.5, 4]


def test_ranks_from_scores_keeps_base_rank_when_missing():
    pairs = pd.DataFrame({"case_id": ["a", "a", "b", "b"], "label": [0, 1, 0, 0],
                          "base_rank": [7.0, 7.0, 250.0, 250.0]})
    r = ranks_from_scores(pairs, np.array([0.9, 0.1, 0.5, 0.4]))
    assert r["a"] == 2 and r["b"] == 250


def test_build_pairs_and_tuning(tmp_path):
    _, _, kb, fz = setup(tmp_path)
    cases = pd.DataFrame([{"case_id": "c1", "disease_id": "OMIM:1", "pmid": "PMID:999",
                           "observed": ["HP:0000003", "HP:0000004"], "excluded": []}])
    pairs = build_pairs(cases, kb, fz, k=2)
    assert len(pairs) == 2 and pairs["label"].sum() == 1
    ranker, grid = SymptomMatchRanker.tune(pairs, a_grid=(0.5, 1.0), b_grid=(0.0,))
    assert len(grid) == 2 and ranker.a in (0.5, 1.0)


def test_simulator_is_reproducible(tmp_path):
    onto, ann, kb, _ = setup(tmp_path)
    a = simulate_patients(ann, onto, kb.diseases, 20, seed=3)
    b = simulate_patients(ann, onto, kb.diseases, 20, seed=3)
    assert a.equals(b)
    assert all(len(o) >= 1 for o in a["observed"])
    assert set(a["disease_id"]) <= set(kb.diseases)


def test_lightgbm_learns_a_simple_rule():
    lgb = pytest.importorskip("lightgbm")  # noqa: F841
    from rarexai.rerank import LightGBMRanker
    rng = np.random.default_rng(0)
    rows = []
    for c in range(200):            # correct disease = highest rev_ic
        rev = rng.random(10)
        for j in range(10):
            feat = dict.fromkeys(FEATURE_NAMES, 0.0)
            feat["rev_ic"] = rev[j]
            feat["fwd_ic"] = rng.random()
            rows.append({"case_id": f"c{c}", "label": int(j == rev.argmax()), "base_rank": 50.0, **feat})
    pairs = pd.DataFrame(rows)
    model = LightGBMRanker(n_estimators=50, min_child_samples=5).fit(pairs)
    r = ranks_from_scores(pairs, model.score(pairs))
    assert (r <= 1).mean() > 0.9
