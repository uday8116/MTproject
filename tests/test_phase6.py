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
