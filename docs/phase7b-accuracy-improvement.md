# Phase 7b: Improving accuracy

Dec 1, 2026 · @maheswarareddy

## Result in one paragraph

We improved the model, mostly by giving it three new, simple features about how many of the disease's symptoms the patient already has, and by looking at 200 candidate diseases instead of 100. On validation papers the correct disease is first for **35.8%** of patients (was 29.3%). On the **test split, which is now used for the second time**, top-1 goes from **35.9% to 40.6%** and top-5 from **46.7% to 50.5%**. The test gain (+4.7 points, interval +2.7 to +7.1) is smaller than the validation gain (+6.5), which is normal when a version is picked because it did best on validation. Three things we expected to help did **not**: a disease prior, tuned LightGBM settings, and averaging five models. The explanations still add up exactly to the model score, and the Phase 6 checks give the same picture as before.

## Test split: used twice, read this first

The Phase 7 test run (model "Phase 4") was the first look. This phase is a **second look**, run after the new model was fixed using validation papers only. Both rows below are real numbers from the same 2,073 test patients (373 papers). Nothing was tuned on the test split, but any further test run would make the test numbers less trustworthy as an estimate, so we should not do a third.

| Model | Top-1 | Top-5 | Top-10 | MRR |
| --- | --- | --- | --- | --- |
| Phase 3 baseline | 19.0% | 36.2% | 41.5% | 0.281 |
| Phase 4 model (first test use) | 35.9% (25.7 to 46.9) | 46.7% (36.4 to 57.3) | 50.3% | 0.409 |
| **New model (second test use)** | **40.6%** (30.6 to 51.4) | **50.5%** (40.6 to 60.7) | 54.0% | 0.452 |

New minus Phase 4 (paired, resampling papers): top-1 +4.7 points (+2.7 to +7.1), top-5 +3.8 (+1.5 to +6.3), MRR +0.043 (+0.025 to +0.061). The separate intervals of the two models overlap a lot because the papers differ so much; the paired difference is the fair comparison.

## What we tried (validation papers, all models trained on train papers only)

| Step | Top-1 | Top-5 | MRR | MRR change vs Phase 4 (95% interval) |
| --- | --- | --- | --- | --- |
| A. Phase 4 model (100 candidates, 14 features) | 29.3% | 49.8% | 0.381 | |
| B. 200 candidates | 31.2% | 49.6% | 0.394 | +0.013 (-0.002 to +0.046) |
| **C. + 3 new coverage features** | **35.8%** | **56.0%** | **0.444** | **+0.063 (+0.016 to +0.094)** |
| D. + disease prior feature | 33.0% | 50.4% | 0.407 | +0.026 (-0.014 to +0.095) |
| E. + LightGBM settings from cross-validation | 32.9% | 51.1% | 0.410 | +0.029 (-0.005 to +0.094) |
| F. + average of 5 seeds | 33.2% | 50.4% | 0.410 | +0.029 (-0.007 to +0.096) |
| G. C + tuned settings | 36.4% | 55.0% | 0.443 | +0.062 (+0.021 to +0.090) |
| H. G + average of 5 seeds | 36.2% | 54.9% | 0.442 | +0.061 (+0.025 to +0.085) |

Rule fixed in advance: the step with the best validation MRR is the final model. That is **step C** (G and H are equal within noise, so we kept the simpler one: one model, default settings).

* **New features (the real gain).** `weighted_coverage` (share of the disease's symptoms the patient has, weighted by how common each is), `covered_fraction` (the same unweighted) and `log_profile_size` (how many symptoms the disease lists). They give the model what the Phase 4 features lacked: how complete the match is, not only how good the best matches are.
* **Wider pool.** The correct disease is among the first 200 candidates for about 71% of validation patients (100 candidates: 66%); more than 200 gains little (300: 72.5%). A modest effect alone.
* **Disease prior** (how many training patients have this disease, own paper left out). It looked useful inside the training cross-validation (MRR 0.41 vs 0.39 without it) but **hurt on validation papers**, where only 40% of diseases appear in the training papers (66% on the test split). The cross-validation split by paper but not by disease, so it overstated the prior. We did not switch it on after seeing test composition, because that would be tuning on the test split.
* **Tuning.** Three-fold cross-validation on train papers (grouped by paper) separated the six settings tried by only about 0.007 MRR. Not worth it.
* **Averaging 5 seeds.** No gain beyond noise (seed noise is about +-0.005 MRR).

## Where the remaining errors are (validation, final model)

| What happens | Patients |
| --- | --- |
| Correct disease first | 35.8% |
| In the top 5, not first | 20.3% |
| Among the candidates but below rank 5 | 16.0% |
| Never among the 200 candidates (includes the 14% with no symptoms left once the paper is hidden) | 28.0% |

Better candidate generation cannot do much more with this similarity (recall saturates around 72% to 75%). The 14% with no symptoms left is a limit of the strict test, not of the model.

## Explanations still work

* The new model is not a tree that TreeSHAP can read (it uses 17 features), but Shapley explanations only need its score, so they work unchanged: adding-up error over 50 validation patients and 5 diseases each is 3.6e-15 (zero in practice).
* The Phase 6 checks were repeated with the new model on the same 769 validation patients (`results/phase6_*_final.csv`). Same picture: Shapley's top-3 deletion drop 2.80 (random 1.21; before 2.50 and 1.07); removing the most-opposing symptom raises the score for 91.8% of patients (random symptom 29.9%); rank correlation after dropping a symptom 0.92 (occlusion 0.80); seed noise unchanged (0.87); the missing-symptom ranking by score gain is still no better than random (0.17 vs 0.18, which is why Phase 7 orders it by frequency); the shuffled-model check gives correlation 0.16. TreeSHAP was skipped for the final model.

## Limits

* Wide intervals (165 validation and 373 test papers). The test gain is real in the paired sense, but expect the size to move with new data.
* About 28% of patients are never retrieved; top-5 of about 50% is still not good enough for clinical use.
* The disease prior might help on data with more repeated diseases; we did not test that.
* RareBench is still not checked (huggingface.co blocked, see Phase 7).

## What was built

| File | What it does |
| --- | --- |
| `src/rarexai/features.py` | `PairFeaturizer(extra=True, prior=...)`: 3 new coverage features and the disease prior. Defaults reproduce Phase 4. |
| `src/rarexai/rerank.py` | `EnsembleBooster` (average of models; same interface as one model). |
| `src/rarexai/explain.py` | The model call uses only as many features as the model was trained on, so old and new models both work. |
| `scripts/run_phase7b.py` | `--stage val`, `--stage val2` (validation only), `--stage test` (second use; refuses to run twice). |
| `scripts/check_final_explanations.py`, `scripts/run_phase6.py --final` | Explanation checks on the new model. |
| `models/final_ensemble/`, `models/final_config.json` | The new model; the demo uses it automatically. |
| `results/phase7b_*.csv` | All numbers above. |
| `tests/test_phase6.py` | 2 more tests (33 in total). |

## Next: Phase 8

Thesis and paper from these tables. If time allows first: the RareBench check, a small human review of explanations, and a better candidate step for the 28% never retrieved.
