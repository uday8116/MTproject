# Phase 4: Baseline Models

Dec 1, 2026 · @maheswarareddy

## Result in one paragraph

A machine-learning re-ranker (LightGBM) puts the correct disease first for **29.3%** of validation patients and in the top 5 for **49.8%**. The Phase 3 baseline gets 12.6% and 32.0% on the same patients. All numbers use leave-one-paper-out testing on the **validation** papers; the test papers are still untouched. A hand-written two-way symptom-matching formula (no learning) also helps, but much less.

## What was built

| Module | File | What it does |
| --- | --- | --- |
| M3 | `src/rarexai/simulate.py` | Makes fake training patients from disease annotations (keeps each symptom with its frequency, swaps some for a parent term, adds 0-2 random symptoms and 0-5 excluded symptoms). |
| M5 | `src/rarexai/features.py` | 14 readable features for each (patient, disease) pair. |
| M6 | `src/rarexai/rerank.py` | Two rankers that re-order the top 100 candidates from the Phase 3 retrieval: a symptom-matching formula and a LightGBM ranker. |
| metrics | `src/rarexai/metrics.py` | Top-k, MRR, and 95% intervals that resample whole papers. |
| run | `scripts/run_phase4.py` | Builds features, trains, evaluates, writes `results/phase4_*.csv`. |

### The features (all computed with the patient's own paper hidden)

| Feature | Plain meaning |
| --- | --- |
| `fwd_ic` | Phase 3 score: how well the patient's symptoms are found in the disease |
| `rev_ic` | Reverse: how well the disease's symptoms (weighted by how frequent they are) are found in the patient |
| `sym_ic` | Average of the two directions |
| `retrieval_rank_log` | Where the Phase 3 retrieval placed this disease |
| `frac_exact`, `frac_well_matched` | Share of patient symptoms listed exactly / matched closely |
| `max_match_ic`, `min_match_ic` | Best and worst single symptom match |
| `coverage_frequent` | Share of the disease's frequent (50% or more) symptoms the patient has |
| `n_missing_very_frequent` | Disease symptoms seen in 80% or more of patients that this patient lacks |
| `excluded_conflict_n`, `excluded_conflict_weight` | Symptoms the doctor marked absent that the disease usually has |
| `n_patient_terms`, `n_excluded_terms` | Sizes of the patient record |

## How the rankers were chosen (no peeking at validation)

- **Symptom matching**: score = a x forward + (1 - a) x reverse - b x excluded conflicts. The weights (a = 0.9, b = 0) were picked on train patients only.
- **LightGBM**: trained on train-split patients (6,029); 10% of train papers (1,206 patients) were held back only to decide when to stop training. Three training sets were compared on those held-back papers: real patients, simulated patients (10,000, made from train-paper annotations only), and both.

## Results on validation papers (1,037 patients, 165 papers, leave-one-paper-out)

| Model | Top-1 | Top-5 | Top-10 | MRR |
| --- | --- | --- | --- | --- |
| Phase 3 baseline (forward match) | 12.6% | 32.0% | 41.6% | 0.227 |
| Symptom matching, two-way (a = 0.5, no learning) | 18.0% | 38.2% | 46.7% | 0.274 |
| Symptom matching, tuned on train (a = 0.9, b = 0) | 17.7% | 36.1% | 45.1% | 0.261 |
| LightGBM, trained on real train patients | **29.3%** | **49.8%** | 54.7% | 0.381 |
| LightGBM, trained on simulated patients only | 12.9% | 25.7% | 33.0% | 0.198 |
| LightGBM, real + simulated | 29.7% | 47.8% | 54.2% | 0.379 |

How much each model beats the Phase 3 baseline (paired, 95% interval from resampling papers):

| Model | Top-1 gain | Top-5 gain |
| --- | --- | --- |
| Symptom matching, two-way | +5.4 points (-7.1 to +14.1) | +6.2 (-6.5 to +14.5) |
| Symptom matching, tuned | +5.0 (+1.4 to +7.5) | +4.1 (+0.4 to +7.0) |
| LightGBM, real | **+16.7 (+9.6 to +22.1)** | **+17.7 (+10.5 to +21.7)** |
| LightGBM, simulated only | +0.3 (-3.5 to +2.6) | -6.4 (-11.3 to +0.7) |
| LightGBM, real + simulated | +17.1 (+9.1 to +22.5) | +15.8 (+8.9 to +20.1) |

Three training seeds of the real-patient LightGBM give top-1 of 29.3%, 30.7%, 30.6% and top-5 of 49.8%, 49.9%, 48.4%.

## What the results mean, and what they do not

- **The learned model is clearly better** than the baseline: its interval is far from zero. The best LightGBM beats the baseline for 43% of patients, ties for 49% and is worse for 7.5%.
- **The no-learning formula is a smaller gain.** The two-way version is not clearly better than the baseline (its interval crosses zero). The tuned version is, but only slightly. Do not claim one of these two beats the other: the untuned one is nominally higher on validation.
- **Excluded symptoms did not help in the hand-written formula.** Every b > 0 made it worse on train patients (see `results/phase4_tuning_grid.csv`). The LightGBM model does use them (`excluded_conflict_n` is among its top features), so the signal is probably not a simple penalty. We have not tested why.
- **Simulated patients did not help.** A model trained only on simulated patients is no better than the baseline. A plausible reason is that simulated patients are made from the same annotations the scorer reads, so they look easier than real ones. This is a guess; we have not tested it. We keep the simulator, since it can be improved later, and we do not use it for the main model.
- **Ceiling.** Re-ranking only reorders the top 100 retrieved diseases, and the correct disease is among them for 65.2% of validation patients. A better retrieval step is the main way to go above that.
- **Ties are reduced, not gone.** 31% of validation patients had a tied rank under the baseline; 12% still do with LightGBM.
- **Uncertainty is large.** The validation split has only 165 papers; the top-1 interval of the best model is 23.6% to 39.2%. The final numbers for the thesis will come from the test split, once, at the end of the project.
- **Features that matter most for LightGBM** (share of total gain): retrieval rank 28%, exact-match share 23%, best single match 7%, closely matched share 7%, reverse match 7%.

## Run it

```bash
python scripts/prepare_data.py     # Phase 3 outputs, needed first
python scripts/run_phase4.py       # several minutes on 4 CPU cores the first time; later runs reuse the cache in data/cache/
pytest -q                          # 13 tests pass
```

The trained model is saved in `models/lgbm_ranker.txt`.

## Next: Phase 5 (weeks 7-9)

Explain every top-5 prediction: symptom-level Shapley values on the patient's own symptoms, and missing expected symptoms. The LightGBM re-ranker from this phase is the model that gets explained.
