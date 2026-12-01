# Phase 5: Explainable Classifier

Dec 1, 2026 · @maheswarareddy

## Result in one paragraph

For any patient, the system now returns the top 5 diseases from the Phase 4 LightGBM model, and for each disease it says, symptom by symptom: which symptoms **support** it, which **pull the score down**, which symptoms the disease **does not explain**, and which expected symptoms are **missing**. The explanation numbers add up exactly to the model's score. This phase does **not** measure how good the explanations are (that is Phase 6), so nothing here says the explanations are correct, only that they are faithful bookkeeping of what the model computed.

## Try it

```bash
# after prepare_data.py and run_phase4.py
python scripts/explain_patient.py --case PMID_23086397_Patient_4
python scripts/explain_patient.py --terms HP:0001250,HP:0001263,HP:0000252 --excluded HP:0001252
python scripts/explain_patient.py --case PMID_23086397_Patient_4 --json out.json   # also saves JSON
pytest -q                                                                              # 21 tests pass
```

For a real patient the command hides that patient's own paper, as in all evaluations. For a new patient (`--terms`) nothing is hidden.

## What each part of an explanation means

| Part | How it is computed | Plain meaning |
| --- | --- | --- |
| **Supports it / pulls down** | Shapley values. The "players" are the patient's own recorded symptoms. A symptom's value is the average change in the model's score when it is added, over every order in which the symptoms could be added. | "How much did this symptom push the score for this disease up or down?" |
| **Adds up exactly** | Sum of all values = score with all symptoms - score with no symptoms. Checked on 100 patients: largest error 0.0000 (rounded to 4 places). | Nothing is hidden or double counted. |
| **Why a symptom matches** | HPO tree. We find the disease symptom that shares the most specific parent with the patient's symptom, and say how they relate: same term, the disease lists a broader or more specific term, or only a shared parent. | "Seizure" in the patient is a broader version of "Focal seizure" listed for the disease. |
| **Not explained** | A patient symptom whose best match has less than half of the symptom's own information content (a design choice, set in `UNEXPLAINED_RATIO`). | The disease has nothing close to this symptom. |
| **Missing expected** | Disease symptoms reported in at least half of its patients that the patient does not have (neither the term, a more specific term, nor its direct parent). Ranked by how much the score would change if the patient had it. If the doctor recorded the symptom (or a broader one) as absent, it says "checked and absent". | "A patient with this disease usually has this; it was not recorded." |

Every frequency is shown with the number of patients it rests on, for example "reported in 1 of 1 patient". HPO often gives 100% from a single case report, so a bare "100%" would overstate the evidence.

### How the Shapley values are computed

- **Up to 8 symptoms: exact.** All 2^8 = 256 subsets are scored.
- **9 or more symptoms: sampled.** Average over 100 random orders. Values are estimates; the largest standard error is shown in the JSON (`std_error`).
- **"No symptoms" baseline.** A patient with no symptoms is scored with all features at their empty values and every disease tied in the middle of the ranking (rank 6,433.5). This is the "Without any symptoms the score would be ..." line.
- The value of a subset is the model's score with the patient's retrieval rank, features and excluded symptoms recomputed for that subset, with the patient's own paper hidden.

## Checks (100 random validation patients, seed 0)

| Check | Result |
| --- | --- |
| Values add up to score minus no-symptom score | largest error 0.0000 |
| Patients explained exactly / by sampling | 64 / 36 |
| Time per patient, exact (8 or fewer symptoms) | median 0.2 s (max 1.2 s) |
| Time per patient, sampled | median 3.0 s; patients with 20 or more symptoms: median 12 s, slowest 63 s |
| Exact vs sampled, 52 patients with 3 to 8 symptoms (top-1 disease) | median largest difference of one symptom's value 0.20; median Spearman correlation 0.95; same strongest symptom in 83% of patients |
| Sampled values, noise level | median of the largest standard error 0.11 |

What this tells you: the bookkeeping is right, and the sampled values are close to the exact ones but not identical: in about 1 patient in 6 the sampled strongest symptom differs from the exact one. Explanations for patients with many symptoms should be read as approximate. Using more random orders would reduce this, at the cost of time.

Eight unit tests back this up: Shapley values on toy games with known answers (additive game, interaction game, adding-up, sampled vs exact), HPO-tree match types, "checked and absent" marking, hiding a paper, and the frequency wording.

## Worked examples

Full text in [docs/phase5-worked-examples.md](phase5-worked-examples.md); data in `results/phase5_examples.json`. The four patients were chosen by a fixed rule, the first validation patient in `results/phase4_val_ranks.csv` that fits each description, not because they look good.

| Example | Patient | Correct disease | Rank (Phase 4) | What it shows |
| --- | --- | --- | --- | --- |
| A | PMID_30622101_patient | Xia-Gibbs syndrome | 1 | A success with 18 symptoms. The top disease is supported by "short foot", "soft skin", "gait ataxia", "scoliosis", "broad forehead", each with its own frequency evidence. |
| B | PMID_19836009_Family_B_II_2 | Weill-Marchesani syndrome 1 | 2 | The model ranked Weill-Marchesani 3 first. Ocular hypertension counts for the wrong disease and against the right one. |
| C | PMID_35962790_Family_A_Individual_1_II_1 | Arthrogryposis, distal, type 12 | 12,330 | A failure that Phase 4 could not avoid: every HPO annotation for this disease comes from the patient's own paper, so with that paper hidden the disease has no symptoms left and cannot be found. The explanation still shows why the top disease (distal arthrogryposis 1A) looks plausible: it supports "absent distal interphalangeal creases" and "talipes equinovarus". |
| D | PMID_32256298_Case_Report | Xia-Gibbs syndrome (the same disease as A, a different patient) | 1 | Another sampled-Shapley case: 15 symptoms and 30 checked-and-absent symptoms. |

## Things the examples showed that you should know

1. **The model is not always clinically sensible, and the explanation exposes it.** In example B, adding a symptom that all 6 reported patients have (for example ectopia lentis) would *lower* the model's score by 0.53. A doctor would expect the opposite. In example B a symptom listed for the wrong disease in only "2 of 12 patients" ("ocular hypertension") gets the second-largest credit. This is the model's behaviour, not an explanation error. Phase 6 will measure how often it happens.
2. **"Missing symptoms" ranking is only as good as the model.** Because many candidate symptoms have similar score changes, their order is close to arbitrary. The JSON keeps up to 12 candidates per disease; the text shows 5.
3. **Frequencies from one case are weak evidence.** Many disease symptoms rest on "1 of 1 patient". The model and the missing-symptom list treat them as 100% frequent. A fix for a later phase: shrink frequencies toward a prior when the patient count is small.
4. **Zero-frequency annotations are treated as present.** 3,072 of 268,177 positive annotation rows (1.15%, in 1,311 diseases) have a frequency of 0 (for example "0 of 15 patients"). The Phase 4 features count them as disease symptoms. They should be treated as absent. We did not change this in Phase 5, because it would change the trained model. It is a candidate fix when the model is retrained.
5. **The weights in "unexplained" are a design choice.** The 0.5 threshold was not tuned.

## What was built

| File | What it does |
| --- | --- |
| `src/rarexai/explain.py` | Shapley values (exact and sampled), HPO-tree matching, missing symptoms, the `Explainer` class, plain-English text. |
| `src/rarexai/features.py` | Small additions: `covered()` made reusable; `frequency_texts()` returns the original frequency text. The 14 features themselves are unchanged (checked: identical to the Phase 4 features on 40 validation patients). |
| `src/rarexai/load.py` | Annotations now also keep the original frequency text (`frequency_raw`). Existing columns are unchanged. |
| `scripts/explain_patient.py` | Explain one patient from the command line (text or JSON). |
| `scripts/run_phase5.py` | Worked examples and the sanity checks above. |
| `tests/test_phase5.py` | 8 new tests (21 in total). |

## Next: Phase 6 (weeks 10-12)

Measure explanation quality, on validation papers first: faithfulness (delete the top-ranked symptoms and watch the score fall, compared with deleting random ones), plausibility (do supporting symptoms match frequent disease symptoms?), readability, stability, and agreement of "missing symptoms" with symptoms doctors recorded as absent. Compare with feature-level TreeSHAP and with the plain similarity breakdown. Because the largest outliers take about a minute per patient, Phase 6 will run explanations in parallel and cache them.
