"""Phase 5 tests: Shapley values, HPO-tree matching, missing symptoms, text. Run with:  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_core import make  # noqa: E402  (tiny hand-made ontology)

from rarexai.explain import (Explainer, frequency_words, render_text,  # noqa: E402
                             shapley_exact, shapley_sampled)
from rarexai.features import PairFeaturizer  # noqa: E402
from rarexai.retrieve import KnowledgeBase  # noqa: E402


# ---- Shapley values on toy games with known answers ------------------------
def test_additive_game():
    w = np.array([1.0, 2.0, 3.0])
    value = lambda mask: [sum(w[i] for i in range(3) if mask >> i & 1)]  # noqa: E731
    phi = shapley_exact(value, 3)
    assert np.allclose(phi[:, 0], w)


def test_interaction_game_splits_credit_equally():
    value = lambda mask: [1.0 if (mask & 1 and mask & 2) else 0.0]  # noqa: E731
    phi = shapley_exact(value, 3)
    assert np.allclose(phi[:, 0], [0.5, 0.5, 0.0])


def test_efficiency_and_two_targets():
    rng = np.random.default_rng(1)
    table = {m: rng.normal(size=2) for m in range(1 << 4)}
    phi = shapley_exact(lambda m: table[m], 4)
    assert np.allclose(phi.sum(axis=0), table[15] - table[0])


def test_sampled_matches_exact_and_keeps_efficiency():
    rng = np.random.default_rng(2)
    table = {m: rng.normal(size=1) for m in range(1 << 5)}
    exact = shapley_exact(lambda m: table[m], 5)
    est, se = shapley_sampled(lambda m: table[m], 5, 2000, np.random.default_rng(3))
    assert np.allclose(est.sum(axis=0), table[31] - table[0])   # exact by construction
    assert np.abs(est - exact).max() < 0.1
    assert (se > 0).all()


# ---- HPO-tree matching, missing symptoms, text -----------------------------
class FakeBooster:
    """Scores a pair by its forward-match feature, so tests need no trained model."""

    def predict(self, matrix, num_threads=1):
        return np.asarray(matrix)[:, 0]


def build(tmp_path):
    onto, ann = make(tmp_path)
    kb = KnowledgeBase(ann, onto)
    return onto, Explainer(kb, PairFeaturizer(kb), FakeBooster(), k=3)


def test_describe_match_kinds(tmp_path):
    onto, ex = build(tmp_path)
    prof = {"HP:0000003": 0.9}                      # disease lists Seizure
    assert ex.describe_match("HP:0000003", prof)["kind"] == "exact"
    assert ex.describe_match("HP:0000004", prof)["kind"] == "shared_parent"   # Delay shares Nervous
    assert ex.describe_match("HP:0000002", prof)["kind"] == "disease_more_specific"  # patient broader
    assert ex.describe_match("HP:0000003", {"HP:0000002": 0.5})["kind"] == "disease_broader"
    assert ex.describe_match("HP:0000006", prof)["shared"] == "HP:0000118"


def test_explain_adds_up_and_lists_missing(tmp_path):
    onto, ex = build(tmp_path)
    result = ex.explain(["HP:0000003"], ["HP:0000004"], n=2)
    assert result.diseases[0].disease_id == "OMIM:1"
    for d in result.diseases:
        total = sum(c.value for c in d.supporting + d.opposing)
        assert d.score_without_symptoms + total == pytest.approx(d.score)
    first = result.diseases[0]
    missing = {m.term: m for m in first.missing}
    assert "HP:0000004" in missing                          # Delay (75%) is expected but not recorded
    assert missing["HP:0000004"].status == "checked and absent"   # ...the doctor excluded it
    assert missing["HP:0000004"].frequency == pytest.approx(0.75)


def test_hidden_paper_changes_the_profile(tmp_path):
    _, ex = build(tmp_path)
    visible = ex.fz.profile("OMIM:1")
    hidden = ex.fz.profile("OMIM:1", hide_reference="PMID:111")
    assert "HP:0000003" in visible and "HP:0000003" not in hidden
    assert ex.fz.frequency_texts("OMIM:1")["HP:0000004"] == "3/4"


def test_frequency_words_and_text(tmp_path):
    onto, ex = build(tmp_path)
    assert frequency_words("1/1", {}) == "reported in 1 of 1 patient"
    assert frequency_words("3/7", {}) == "reported in 3 of 7 patients"
    assert frequency_words("25%", {}) == "about 25% of patients"
    assert frequency_words(None, {}) == "frequency unknown"
    text = render_text(ex.explain(["HP:0000003"], [], n=2), onto.names)
    assert "Symptoms that support it" in text and "Seizure" in text
