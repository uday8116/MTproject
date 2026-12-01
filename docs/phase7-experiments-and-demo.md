# Phase 7: Experiments, final test, and demo

Dec 1, 2026 · @maheswarareddy

## Result in one paragraph

We tried to improve the model by fixing two known data quirks. **The fixes did not help on validation papers** (slightly worse, not clearly), so by the rule we set in advance the final model is **the same Phase 4 model**. We then used the **test split once**: the learned model puts the correct disease first for **35.9%** of 2,073 unseen patients and in the top 5 for **46.7%**, against 19.0% and 36.2% for the simple Phase 3 baseline (top-1 gain +16.9 points, interval +9.1 to +27.2). About a third of patients cannot be solved by this pipeline at all (see error analysis). The missing-symptom list is now ordered by plain frequency, because Phase 6 showed the score-based order was no better than random. The outside check on RareBench **was not done**: its data sits on huggingface.co, which this environment blocks. A small demo app is included.

## 1. Model fixes (validation papers only)

Two quirks were known from Phase 5. Each fix changes only how disease symptom frequencies are read; candidates, training patients and settings stayed the same.

* **Frequency 0:** annotations like "0 of 15 patients" counted as symptoms of the disease. Fix: ignore them.
* **Frequencies from one or two patients:** "1 of 1" counted as 100%. Fix: use (k + 0.5) / (n + 1), so "1 of 1" becomes 75% and large samples barely change.

| Version | Top-1 | Top-5 | MRR | MRR change vs Phase 4 (95% interval) |
| --- | --- | --- | --- | --- |
| Phase 4 model (as before) | 29.3% | 49.8% | 0.381 | |
| + ignore frequency 0 | 29.1% | 48.4% | 0.378 | -0.003 (-0.021 to +0.006) |
| + shrink small samples | 29.1% | 47.0% | 0.369 | -0.012 (-0.032 to +0.015) |
| + both | 28.1% | 47.6% | 0.365 | -0.016 (-0.030 to +0.006) |

No version beats the original and all intervals include zero, so the honest summary is "no measurable effect, if anything slightly worse". Rule fixed in advance: the version with the best validation MRR is final, so the final model is the Phase 4 model (retraining it gave exactly the same test ranks). The two fixes remain available as options (`PairFeaturizer(fix_zero=..., shrink=...)`), but are **off by default**. Retrieval of the first 100 candidates was not changed by these fixes; that is a limitation of this test.

## 2. Ablations (validation papers)

Remove one group of features, retrain, compare with the full model (MRR 0.381):

| Removed | Top-1 | MRR | MRR change (95% interval) |
| --- | --- | --- | --- |
| Nothing (full model) | 29.3% | 0.381 | |
| Reverse-match features (does the patient have the disease's symptoms) | 22.9% | 0.308 | -0.074 (-0.127 to +0.006) |
| Excluded-symptom features | 27.3% | 0.363 | -0.018 (-0.070 to +0.015) |
| Retrieval rank | 28.5% | 0.377 | -0.004 (-0.018 to +0.004) |
| Match-shape features | 27.7% | 0.359 | -0.022 (-0.037 to -0.009) |
| Forward match only | 10.2% | 0.204 | -0.177 (-0.217 to -0.122) |
| Same model, other training seeds (1, 2) | 30.7%, 30.6% | 0.388, 0.385 | seed noise about +-0.005 |

The large step comes from looking in both directions (patient to disease and disease to patient). Excluded-symptom features and the retrieval rank add little that we can measure with 165 validation papers.

## 3. Error analysis (validation papers, final model)

Why is the correct disease not first? (1,037 patients)

| What happens | Patients |
| --- | --- |
| Correct disease ranked first | 29.3% |
| In the top 5 but not first | 20.4% |
| Among the 100 candidates but ranked below 5 | 15.4% |
| Has symptoms, but never reached the 100 candidates | 20.8% |
| No symptoms left once the patient's own paper is hidden, so it cannot be found | 14.0% |

* **35% of patients (the last two rows) are lost before the learned model can help**: retrieval misses the disease, or the knowledge base has nothing else about it. Improving the re-ranker cannot fix these. The 14% case is partly an artefact of the strict "hide the paper" test; in real use the disease would not lose its source.
* Accuracy does not rise with more symptoms (top-1: 29% with 1 to 2 symptoms, 29% with 3 to 5, 32% with 6 to 10, 26% with 11 or more).
* Practical reading: 50% top-5 means the tool suggests the right disease among five about half the time, which is not enough for use without a doctor.

## 4. Final test run (test split, run once)

2,073 patients from 373 papers; each patient's own paper hidden. Intervals resample whole papers; they are wide.

| Model | Top-1 | Top-5 | Top-10 | MRR |
| --- | --- | --- | --- | --- |
| Phase 3 baseline (forward match) | 19.0% (15.0 to 24.2) | 36.2% (27.3 to 45.5) | 41.5% | 0.281 |
| Symptom matching, two-way (no learning) | 16.9% (12.5 to 22.2) | 37.4% (28.8 to 47.0) | 42.6% | 0.259 |
| **Final LightGBM (= Phase 4 model)** | **35.9%** (25.7 to 46.9) | **46.7%** (36.4 to 57.3) | 50.3% | 0.409 |

* LightGBM minus Phase 3 baseline: top-1 **+16.9 points** (+9.1 to +27.2), top-5 +10.6 (+7.8 to +13.6), MRR +0.129 (+0.078 to +0.191). The gain seen on validation (+16.7) repeats on test.
* The no-learning formula is not clearly different from the baseline (top-1 -2.1, interval -6.6 to +2.8). The gain comes from learning.
* The test split was used once. No choice was made using it.

## 5. What changed in the explanations

The missing-expected-symptom list is now ordered by how common the symptom is in the disease (then rarity), not by score change. Phase 6 showed the score-based order was no better than random (precision@5 0.18 vs 0.18) and plain frequency was equal, so the simpler honest order is used. The score change is still stored in the JSON for anyone who wants it. Phase 5 worked examples are unchanged, because the model is unchanged.

## 6. Outside check on RareBench: not done here (done later, see Phase 7c)

RareBench's patient data is on huggingface.co. This cloud environment blocks that host; a request to allow it was added to the environment, but the download was then refused by the session's safety check, so I did not work around it. No numbers are reported. **To do it:** allow huggingface.co in the project's network settings and tell me, or download the five sets (RAMEDIS, MME, HMS, LIRICAL, PUMCH_ADM) yourself. Caution for later: some of these cases come from published papers that may also be in our data, so overlap must be checked first.

## 7. Demo

`streamlit run app/demo.py` opens a page where you search symptoms by name (or paste HPO ids), mark them present or absent, and see the top 5 diseases with the Phase 5 explanation text. It carries a visible "research prototype, not for diagnosis" warning. It was started and the server answered healthy; the helper functions are tested (`tests/test_phase6.py`). I did not click through the page in a browser.

## What we can and cannot claim

* **Can:** the learned re-ranker clearly beats the simple baseline on unseen papers, validated on validation and test; looking at both directions of the match is what matters; the explanation is faithful to the model (Phase 6).
* **Cannot:** that the data fixes help (they did not); that results hold on outside data (not tested); that the explanations are clinically useful (no doctor study); performance for real clinical use (top-5 about 47%).
* **Weak spots:** wide intervals (373 test papers, 165 validation papers); a third of patients are unreachable for this pipeline; one trained model per version (seed noise about +-0.005 MRR).

## What was built

| File | What it does |
| --- | --- |
| `scripts/run_phase7.py` | `--stage val`: versions, ablations, error analysis. `--stage test`: the single test run (refuses to run twice). |
| `src/rarexai/features.py` | `PairFeaturizer(fix_zero, shrink)` options, `shrink_fraction`. Defaults give the Phase 4 behaviour. |
| `src/rarexai/explain.py` | Missing symptoms listed by frequency. |
| `src/rarexai/demo_core.py`, `app/demo.py` | The demo. |
| `tests/test_phase6.py` | 4 more tests (31 in total). |
| `results/phase7_*.csv` | All numbers above. |

## Next: Phase 8 (paper and thesis)

Write the thesis chapters and a paper draft from these tables. Open items worth doing first if time allows: the RareBench check, a small human review of explanations, and retraining with better retrieval (20.8% of patients never reach the candidate list).
