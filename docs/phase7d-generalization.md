# Phase 7d: Why RAMEDIS is weak, and a generalization trade-off

Dec 1, 2026 · @maheswarareddy

## Result in one paragraph

RAMEDIS is weak because **our model learned from patients whose diseases are mostly different from RAMEDIS diseases**. Only 17% of RAMEDIS patients have a disease for which our training data contains any real patient. For the other 83%, the learned model is no better than the plain Phase 3 baseline and worse in top-5 (22% against 37%). Two more differences add to it: RareBench patients come with no "doctor says absent" symptoms (87% of our patients have them; removing them from our own validation patients costs 4.5 points of top-1), and RAMEDIS patients are short lists of lab findings, with one disease (phenylketonuria) making up 24% of them. We tried five fixes. **Some of them clearly help on RareBench (RAMEDIS top-5 from 30% to 39% on the held-out half) but cost accuracy on our own data (validation MRR from 0.444 to 0.37), so by the rule we set in advance none was adopted.** That is a real trade-off between fitting our own data and generalizing, not a free improvement.

## Fair-play rules for this phase

RareBench is outside data, so improving on it can easily turn into tuning on it. To limit that:
* RAMEDIS was split once at random (seed 0) into a **dev half** (312 patients, used to understand the problem and choose a model) and a **held-out half** (312 patients, never used for choosing). The other three RareBench sets (HMS, LIRICAL, MME; 498 patients) are a **guard**: a chosen model must not be worse there.
* Rule written before running: pick the variant with the best RAMEDIS-dev MRR, provided our own validation MRR and the guard MRR are not more than 0.01 below the Phase 7b model. If no variant passes, keep the Phase 7b model.
* Our own test split was **not used** in this phase (it has already been used twice).
* The held-out half was printed for every variant in one table, but it played no part in the choice. As no variant was chosen, there is no selection effect.

## Why is RAMEDIS weak? (dev half, 312 patients)

| Question | Patients | Phase 7b top-1 / top-5 | Compared with | Top-1 / top-5 |
| --- | --- | --- | --- | --- |
| Disease has real training patients | 48 | 35.4% / 62.5% | plain baseline | 22.9% / 41.7% |
| Disease has no real training patients | 264 | 7.6% / 22.3% | plain baseline | 9.8% / 36.7% |
| Our validation patients, excluded symptoms removed | 1,037 | 31.3% / 48.6% | same model with them (normal) | 35.8% / 56.0% |

1. **Unseen diseases (main cause).** Where the model has met real patients of the disease, it clearly beats the baseline (35% against 23% top-1, but only 48 patients). Where it has not (83% of RAMEDIS), it loses to the baseline in top-5. Our training patients are mostly neurological and malformation cases; RAMEDIS is inborn errors of metabolism. The model seems to rely on patterns that go with the diseases it has seen. (This is a reading of the numbers, not a proven mechanism.)
2. **No excluded symptoms.** Our model uses "the doctor ruled this out" features, and 87% of our patients have them; RareBench patients have none. Removing them from our own validation patients lowers top-1 from 35.8% to 31.3% and top-5 from 56.0% to 48.6%.
3. **Hard patients.** RAMEDIS patients have a median of 7 lab-like terms (for example "hyperphenylalaninemia", "hypertyrosinemia"), often with unrelated terms mixed in. Example: a phenylketonuria patient with 3 terms is ranked 29th by the new model and 7th by the baseline, with a mitochondrial disease first. In RAMEDIS, 74 diseases occur, and phenylketonuria alone is 24% of patients.
4. **Not the cause:** retrieval. For 91% of RAMEDIS patients the correct disease is among the 200 candidates, the same as for the other three sets (91%).

## Five fixes tried (models trained on our training papers only, 3 seeds each)

MRR (top-1 / top-5 in brackets for RAMEDIS held-out); our own validation in the last column:

| Model | RAMEDIS dev MRR | RAMEDIS held-out MRR (top-1 / top-5) | Guard MRR | Our validation MRR |
| --- | --- | --- | --- | --- |
| Phase 7b model | 0.208 | 0.221 (11.9% / 29.5%) | 0.536 | **0.444** |
| V1 drop the excluded-symptom features | 0.215 | 0.244 (13.8% / 34.3%) | 0.550 | 0.426 |
| V2 monotone constraints | 0.251 | 0.282 (17.0% / 38.8%) | 0.552 | 0.343 |
| V3 V1 + monotone | 0.246 | 0.289 (18.0% / 39.4%) | 0.562 | 0.366 |
| V4 V3 + simulated patients | 0.235 | 0.265 | 0.569 | 0.319 |
| V5 V1 + simulated patients | 0.239 | 0.260 | 0.566 | 0.364 |

"Monotone constraints" force the model to rank a disease higher when the match gets better (for example more symptoms covered), never lower. Simulated patients (made from disease annotations) cover all diseases.

* Every fix improves RareBench (RAMEDIS and guard sets), mostly by 0.02 to 0.07 MRR. Monotone constraints help most.
* Every fix lowers our own validation MRR, from slightly (-0.018 for dropping excluded features) to a lot (-0.10 to -0.12 with monotone constraints or simulated patients).
* By the rule (validation and guard not more than 0.01 below Phase 7b), none passes: so **the Phase 7b model stays the final model.**

## What to say in the thesis

* The model is accurate on diseases similar to those in the training data and degrades toward the plain baseline on disease families it has not seen. It is not a general diagnostic tool.
* There is a trade-off. A model without excluded-symptom features and with monotone constraints (V3) generalizes better to RareBench (RAMEDIS held-out top-5 39% against 30%) and has the useful property that adding a typical symptom can never lower a score (a quirk noted in Phase 5), but it gives up about 0.08 MRR on our own data. Which to prefer depends on the target use. We did not run it on our test split.
* We did not find a model that wins everywhere. We did not try to blend the models after seeing these results, because that would start tuning on RareBench.

## Limits

* RareBench has no paper ids and some sets may overlap with the knowledge base (Phase 7c). RAMEDIS is less affected.
* RAMEDIS dev and held-out halves are random halves of one dataset, so they are not independent in every way (same diseases and patient style).
* Only 48 dev patients have a disease with training patients, so the first row is a rough estimate.
* Intervals were not computed for the variant table (single run per variant); differences below about 0.02 MRR should not be read as real.

## What was built

| File | What it does |
| --- | --- |
| `scripts/run_generalization.py` | Diagnosis, the five variants, the pre-set selection rule. Needs `run_phase7b.py` and `download_rarebench.py` first. |
| `results/phase7d_*.csv` | Diagnosis table, variant table, selection result. |
