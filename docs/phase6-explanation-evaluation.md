# Phase 6: How good are the explanations?

Dec 1, 2026 · @maheswarareddy

## Result in one paragraph

We tested the Phase 5 explanations on 769 validation patients (146 papers, 4 to 20 symptoms each) without touching the test split. **Three things look good:** the symptoms our explanation ranks highest really are the ones the model needs (removing them drops the score about 3 times more than removing random symptoms); the symptoms it calls "pulling the score down" really do raise the score when removed (91% of patients, against 29% for a random symptom); and the explanation stays steady when one symptom is dropped (rank correlation 0.92). **Three things are weak or negative:** (1) a plain model-free baseline, "how well does the disease's own symptom list match this symptom", is almost as good as Shapley, so Shapley is not a big step up on these tests; (2) simple "remove one symptom and look" (occlusion) beats Shapley on the single-symptom deletion test; (3) the **missing-symptom suggestions show no evidence of being better than random** at pointing to symptoms that doctors recorded as absent (precision@5 0.18 vs 0.18 for random). These are results about whether the explanation reflects the *model*. They do not say the model's reasoning is medically right, and no doctor has judged them.

## How we tested (decided before running)

* **Patients:** validation patients with 4 to 20 symptoms (769 of 1,037; the others have too few symptoms to delete from, or take too long). The explained disease is the model's **top-1 disease**, right or wrong (it is right for 32% of these patients). Each patient's own paper is hidden.
* **Methods compared** (each gives one number per patient symptom):

| Method | What it is | Uses the model? |
| --- | --- | --- |
| Shapley | our Phase 5 explanation | yes |
| Occlusion | score with all symptoms minus score without this one | yes |
| Solo | score with only this symptom minus score with none | yes |
| Match-IC | how well the disease's own symptoms match this symptom (the plain similarity breakdown) | no |
| IC | how rare the symptom is | no |
| Random | random order, average of 20 orders | no |

* **TreeSHAP** explains the 14 summary features, not symptoms, so it cannot take part in symptom tests. We report only which features it points at.
* **Numbers:** mean over patients with a 95% interval from resampling whole papers (patients of one paper are not independent). "Better than random" means the interval of the difference excludes zero.

## Results

All numbers: `results/phase6_*.csv`; one row per patient in `results/phase6_per_patient.csv`. Score units are the model's score (the typical gap between all symptoms and none is about 5 to 6).

### 1. Faithfulness: do the top-ranked symptoms matter to the model?

Remove the top-k symptoms of each method; the bigger the **score drop**, the better. Keep only the top-k; the bigger the **score gain over no symptoms**, the better.

| Method | Drop, k=1 | Drop, k=2 | Drop, k=3 | Keep only, k=1 | k=2 | k=3 |
| --- | --- | --- | --- | --- | --- | --- |
| Shapley | 1.12 | 1.89 | **2.50** | 3.88 | **4.81** | **5.37** |
| Occlusion | **1.17** | 1.82 | 2.34 | 3.73 | 4.60 | 5.22 |
| Solo | 0.94 | 1.73 | 2.39 | **3.96** | 4.66 | 5.14 |
| Match-IC (no model) | 1.03 | 1.71 | 2.24 | 3.70 | 4.50 | 4.97 |
| IC (no model) | 0.68 | 1.21 | 1.64 | 2.82 | 3.49 | 4.03 |
| Random | 0.34 | 0.70 | 1.07 | 2.77 | 3.06 | 3.57 |

* Shapley beats random by a wide margin on every column (for example k=1 drop: +0.78, interval 0.72 to 0.88).
* Shapley vs the others (paired, `phase6_shapley_vs_others.csv`): better than occlusion at k=2 and 3 (drop +0.07 and +0.15, intervals above zero) but **worse at k=1** (-0.05); better than Solo except Solo wins "keep only one symptom" (-0.08); better than Match-IC everywhere, but by small amounts (+0.09 to +0.26 in drop).
* Rare symptoms (IC) are barely better than random. Rarity alone is not a good explanation.
* The pattern is the same for patients explained exactly and by sampling, and for patients whose top disease is right or wrong.

**How to read this honestly.** These tests ask the same model the same kind of question that Shapley and occlusion are built from, so they are partly circular. Occlusion is *defined* to win the k=1 deletion test and Solo the k=1 keep-only test; that they win by only a little is not a surprise. The most informative comparisons are against the two model-free baselines: the model-based methods beat IC clearly and Match-IC only modestly.

### 2. Do "pulling down" symptoms really pull down?

For the 560 patients where Shapley finds at least one negative symptom, removing the most negative one **raised** the score in **91%** of patients (interval 86% to 93%). Removing a random symptom raised it in 29%. This is a real check of the sign of the values (for Shapley it is not guaranteed by construction).

### 3. Plausibility: can the disease explain the symptoms it is credited to?

Share of top-k symptoms for which the disease has a related symptom (not "unexplained" in the Phase 5 sense): about 100% for all model-based methods and Match-IC, 91% for random, 77% for IC. **This test is nearly saturated and weak**: it mostly shows the model credits symptoms the disease knows, not that the credit is clinically right. It is also partly circular because the same matching feeds the model features.

### 4. Stability

| Test | Shapley | Occlusion | Solo, IC, Match-IC |
| --- | --- | --- | --- |
| Drop one random symptom: rank correlation of the others | **0.92** | 0.79 | 1.00 (by construction: they ignore other symptoms) |
| Same strongest symptom after the drop | 85% | 76% | 100% |
| Different random seed (only for patients with 9 or more symptoms, 326 patients): rank correlation | 0.87 | not applicable | not applicable |
| Same strongest symptom with a different seed | 75% | | |

Among the methods that use the model and the other symptoms, Shapley is the steadiest. For patients with many symptoms the sampling noise is real: in one case in four a second seed picks a different strongest symptom. Using more random orders would reduce it at the cost of time. The model-free methods are perfectly stable only because they never look at the other symptoms.

### 5. Missing expected symptoms: **negative result**

Question: when we list expected symptoms the patient lacks, do they match symptoms the doctor explicitly recorded as **absent**? (Doctors usually record absence of a symptom they expected, so it is a rough answer key, not a true one.) For the correct disease, with the doctor's absent-list hidden from the model, we ranked up to 40 candidate symptoms three ways and looked at the top 5 (374 patients where the test can run).

| Ranking | Precision@5 (95% interval) | At least one hit in top 5 |
| --- | --- | --- |
| Model score change (our method) | 0.180 (0.123 to 0.219) | 56% |
| Plain frequency in the disease | 0.189 (0.055 to 0.232) | 53% |
| Random | 0.181 (0.124 to 0.213) | 58% |

There is **no measurable difference**: our ranking is not better than random or than plain frequency (difference to random -0.001, interval -0.014 to +0.020). The Phase 5 warning is confirmed: the order of missing symptoms is close to arbitrary. The list of expected-but-absent symptoms is still *correct as a list* (every item is a frequent symptom of the disease the patient lacks), but its *ranking by score change* should not be presented as meaningful. Because the answer key is a proxy and the list was capped at 40 frequent symptoms, this is weak evidence either way; it is certainly not evidence for the ranking.

### 6. Sanity check: does the explanation depend on the trained model?

We trained the same model on labels shuffled within each patient and explained 150 patients with both models. Rank correlation of the symptom values between the real and the shuffled model averages **0.15** (spread from -1 to 1); the same strongest symptom 31% of the time vs 19% by chance. So the explanations clearly change with the model, as they should, but are not totally unrelated, because the shuffled model still sees the same features. This test is passed only loosely.

### 7. TreeSHAP (feature level)

For the same 150 patients, the features that move the top-1 score most (mean absolute TreeSHAP): share of patient symptoms exactly annotated for the disease (1.47; largest for 53% of patients), retrieval rank (0.89), conflicts with doctor-excluded symptoms (0.78), reverse similarity (0.60). So the model leans mainly on exact matches and excluded-symptom conflicts. This says *what kind* of evidence the model uses; it cannot say *which patient symptom* mattered, which is why the symptom-level explanation is needed. The two were not compared as better or worse.

## What we can and cannot claim

* **Can claim:** on validation data, the symptom-level Shapley explanation is faithful to the model (clearly better than random and than symptom rarity, and slightly better than a model-free similarity breakdown), its negative values have the right sign, and it is steadier than occlusion when one symptom is dropped.
* **Cannot claim:** that it beats occlusion in general (it wins at k=2 and 3, loses at k=1); that the explanations are clinically correct or helpful (no doctors, no human study; readability was not measured); that the missing-symptom ranking is useful (it is not shown to be); anything about the test split (not used).
* **Limits:** tests are partly circular; only 146 papers, so intervals are wide; the model is right for only 32% of these patients and the explanations are of what the model did, right or wrong; patients with fewer than 4 or more than 20 symptoms were left out; the shuffled-model check and TreeSHAP used 150 patients; sampled Shapley is approximate.

## What was built

| File | What it does |
| --- | --- |
| `src/rarexai/explain.py` | New `PatientGame`: one cache of model scores for every symptom subset, shared by all methods. Phase 5 output is unchanged (checked: identical to the saved Phase 5 examples). |
| `src/rarexai/xeval.py` | The six methods, deletion/keep-only tests, sign test, stability, missing-symptom test. |
| `src/rarexai/metrics.py` | Added `bootstrap_mean` and `paired_mean_diff` (resampling papers). |
| `scripts/run_phase6.py` | Runs everything on validation patients (about 6 minutes on 4 cores) and writes `results/phase6_*.csv`. |
| `tests/test_phase6.py` | 7 new tests (28 in total). |

## Next: Phase 7

Candidate steps, in order of value: (1) fix the model's known quirks (zero-frequency annotations, frequencies from a single patient) and retrain, because Phase 6 shows explanations inherit the model's behaviour; (2) either drop the missing-symptom ranking or find a better answer key; (3) a small readability check by people if a doctor or colleague is available; (4) the final run on the test split, once, plus an outside dataset check; (5) a demo page.
