"""Phase 6 tests: evaluation helpers on the toy ontology. Run with:  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_phase5 import build  # noqa: E402  (toy knowledge base + fake scorer)

from rarexai.metrics import bootstrap_mean, paired_mean_diff  # noqa: E402
from rarexai.xeval import (METHODS, attributions, evaluate_patient, missing_symptom_test,  # noqa: E402
                           order_of)

SYMPTOMS = ["HP:0000003", "HP:0000004", "HP:0000005", "HP:0000006"]


def test_game_cache_and_adding_up(tmp_path):
    _, ex = build(tmp_path)
    game = ex.game(SYMPTOMS, [], [0, 1])
    first = game.value(5)
    assert game.value(5) is first                      # second call comes from the cache
    phi, _, method = game.shapley()
    assert method == "exact"
    assert np.allclose(phi.sum(axis=0), game.value(game.full) - game.value(0))


def test_sub_game_uses_same_scores(tmp_path):
    _, ex = build(tmp_path)
    game = ex.game(SYMPTOMS, [], [0])
    phi, _, _ = game.shapley(players=[0, 2, 3])        # symptom 1 is left out
    assert np.allclose(phi.sum(axis=0), game.value(0b1101) - game.value(0))


def test_attributions_have_one_number_per_symptom(tmp_path):
    _, ex = build(tmp_path)
    game = ex.game(SYMPTOMS, [], [0])
    profile = ex.fz.profile(ex.kb.diseases[0])
    attrs = attributions(game, ex, profile, [0, 1, 2, 3])
    assert set(attrs) == set(METHODS)
    assert all(len(a) == 4 for a in attrs.values())
    # one symptom's occlusion equals "all minus all-without-it"
    assert attrs["occlusion"][0] == pytest.approx(game.value(15)[0] - game.value(14)[0])


def test_order_of_breaks_ties_with_given_order():
    attr = np.array([1.0, 3.0, 3.0, 0.0])
    assert list(order_of(attr, np.array([0, 2, 1, 3]))) == [2, 1, 0, 3]


def test_evaluate_patient_numbers_are_consistent(tmp_path):
    _, ex = build(tmp_path)
    row = evaluate_patient(ex, SYMPTOMS, [], None, "OMIM:1", seed=0)
    assert row["n_symptoms"] == 4 and row["method_exact"] == 1
    for name in METHODS + ["random"]:
        assert 0 <= row[f"{name}__plaus1"] <= 1
        assert np.isfinite([row[f"{name}__del{k}"] for k in (1, 2, 3)]).all()
        assert np.isfinite([row[f"{name}__ins{k}"] for k in (1, 2, 3)]).all()
    assert row["top_correct"] in (0, 1)


def test_missing_symptom_test_skips_when_it_cannot_run(tmp_path):
    _, ex = build(tmp_path)
    assert missing_symptom_test(ex, SYMPTOMS[:1], [], None, "OMIM:1") is None          # nothing excluded
    assert missing_symptom_test(ex, SYMPTOMS[:1], ["HP:0000004"], None, "OMIM:999") is None  # unknown disease
    assert missing_symptom_test(ex, SYMPTOMS[:1], ["HP:0000004"], None, "OMIM:1") is None     # pool too small


def test_bootstrap_mean_skips_nan_and_pairs_papers():
    values = [1.0, 3.0, np.nan, 5.0]
    papers = ["a", "a", "b", "c"]
    mean, lo, hi = bootstrap_mean(values, papers, n_boot=200)
    assert mean == pytest.approx(3.0) and lo <= mean <= hi
    d, dlo, dhi = paired_mean_diff([2.0, 4.0], [1.0, 1.0], ["a", "b"], n_boot=200)
    assert d == pytest.approx(2.0) and dlo <= d <= dhi


# ---- Phase 7: model-quirk fixes -------------------------------------------
def test_shrink_fraction():
    from rarexai.features import shrink_fraction
    assert shrink_fraction(1.0, "1/1") == pytest.approx(0.75)
    assert shrink_fraction(1.0, "6/6") == pytest.approx(6.5 / 7)
    assert shrink_fraction(0.5, "30/60") == pytest.approx(0.5)
    assert shrink_fraction(0.25, "25%") == 0.25 and shrink_fraction(0.5, None) == 0.5


def test_fix_zero_and_shrink_change_profiles_only_when_asked(tmp_path):
    from rarexai.features import PairFeaturizer
    import pandas as pd
    _, ex = build(tmp_path)
    kb = ex.kb
    base = PairFeaturizer(kb)
    ann = kb.annotations.copy()
    ann.loc[ann.index[0], ["frequency", "frequency_raw"]] = [0.0, "0/5"]
    kb.annotations = ann
    term, disease = ann.iloc[0]["hpo_id"], ann.iloc[0]["disease_id"]
    assert term in PairFeaturizer(kb).profile(disease)                  # default: treated as present
    assert term not in PairFeaturizer(kb, fix_zero=True).profile(disease)


def test_demo_helpers_and_missing_order(tmp_path):
    from rarexai.demo_core import parse_term_ids, search_terms
    onto, ex = build(tmp_path)
    assert search_terms(onto.names, "seiz")[0][0] == "HP:0000003"
    assert search_terms(onto.names, "  ") == []
    ok, bad = parse_term_ids("hp:0000003, HP:0000004;HP:9999999,HP:0000003", onto.names)
    assert ok == ["HP:0000003", "HP:0000004"] and bad == ["HP:9999999"]
    # missing symptoms are listed most frequent first (Phase 6: score-change order was no better than random)
    for d in ex.explain(["HP:0000006"], [], n=2).diseases:
        freqs = [m.frequency for m in d.missing]
        assert freqs == sorted(freqs, reverse=True)


# ---- Phase 7b: accuracy features and the model average ---------------------
def test_extra_features_and_prior_leave_own_paper_out(tmp_path):
    from rarexai.features import EXTRA_FEATURE_NAMES, FEATURE_NAMES, PairFeaturizer
    _, ex = build(tmp_path)
    kb = ex.kb
    plain = PairFeaturizer(kb)
    fz = PairFeaturizer(kb, extra=True, prior={"OMIM:1": {"PMID:7": 2, "PMID:8": 1}})
    a = plain.features(["HP:0000003"], [], "OMIM:1")
    b = fz.features(["HP:0000003"], [], "OMIM:1")
    assert len(a) == len(FEATURE_NAMES) and len(b) == len(FEATURE_NAMES) + len(EXTRA_FEATURE_NAMES)
    assert np.allclose(a, b[:len(a)])                                  # the first 14 are unchanged
    prior_col = len(FEATURE_NAMES) + EXTRA_FEATURE_NAMES.index("log_prior_cases")
    assert b[prior_col] == pytest.approx(np.log1p(3))
    hidden = fz.features(["HP:0000003"], [], "OMIM:1", hide_reference="PMID:7")
    assert hidden[prior_col] == pytest.approx(np.log1p(1))             # patients of the hidden paper are not counted
    assert 0 <= b[len(FEATURE_NAMES) + 1] <= 1 and 0 <= b[len(FEATURE_NAMES) + 2] <= 1


def test_ensemble_explanations_still_add_up(tmp_path):
    from rarexai.rerank import EnsembleBooster

    class Fwd:
        def predict(self, x, num_threads=1, **kw):
            return np.asarray(x)[:, 0]

    class Rev:
        def predict(self, x, num_threads=1, **kw):
            return 2 * np.asarray(x)[:, 1]

        def num_feature(self):
            return 14

    _, ex = build(tmp_path)
    ens = EnsembleBooster([Fwd(), Rev()])
    ens.boosters[0].num_feature = lambda: 14
    ex.booster = ens
    res = ex.explain(["HP:0000003", "HP:0000004", "HP:0000006"], [], n=2)
    for d in res.diseases:
        assert d.score_without_symptoms + sum(c.value for c in d.supporting + d.opposing) == pytest.approx(d.score)
