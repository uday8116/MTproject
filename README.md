# Explainable AI-Based Classification of Rare Genetic Disorders Using Clinical Phenotypes and HPO

M.Tech project. Given a patient's symptoms written as Human Phenotype Ontology (HPO) terms, the system
suggests the **5 most likely rare genetic diseases**, and for each one explains **which of the patient's
symptoms support it** and **which expected symptoms are missing**. The project also measures how good
those explanations are.

_Last updated: 1 December 2026 (Phases 1 to 7, 7b, 7c and 7d done, Phase 8 next)._

**Reports (Word):** [Phase 1 project report (DRAFT, placeholders for name, SRN and guide)](docs/reports/Phase1_Project_Report_DRAFT.docx) · [preview PDF](docs/reports/Phase1_Project_Report_DRAFT_preview.pdf) · [Project progress summary](docs/reports/Project_Progress_Summary.docx)

## Chosen novelty: Idea A

An **ontology-aware explainable classifier**:

1. **Top-5 disease predictions** from a learned re-ranker on top of HPO similarity.
2. **Symptom-level explanations**: Shapley values where the "players" are the patient's own recorded
   symptoms (not thousands of HPO ancestor features), so credit is always shown on terms a doctor wrote.
3. **Missing expected symptoms**: frequent disease symptoms the patient does not have, checked against
   the symptoms doctors actually recorded as absent.
4. **Explanation-quality evaluation**: faithfulness (deletion and insertion tests), plausibility,
   readability and stability, all under leakage-free leave-one-paper-out testing.

Leakage-free testing itself is already published (Ahmed et al. 2026, Jiang et al. 2026, Angulo et al. 2026),
so we adopt it and cite it; it is not claimed as our contribution.

## Progress at a glance

| Phase | What | Weeks | Status |
| --- | --- | --- | --- |
| 1 | Problem understanding, literature survey, gaps, novelty ideas, datasets | 1 | ✅ Done |
| 2 | Wider novelty check, system design, feasibility check, code plan | 2 | ✅ Done |
| 3 | Data setup: load, clean, leakage-free split, similarity baseline | 3 | ✅ Done |
| 4 | Baseline models (two-way matching + LightGBM re-ranker) | 4 to 6 | ✅ Done |
| 5 | Explainable classifier (symptom-level Shapley + missing symptoms) | 7 to 9 | ✅ Done |
| 6 | Explanation evaluation | 10 to 12 | ✅ Done |
| 7 | Experiments and demo app | 13 to 14 | ✅ Done |
| 7b | Accuracy improvement (second use of the test split) | extra | ✅ Done |
| 7c | Outside check on RareBench | extra | ✅ Done |
| 7d | Why RAMEDIS is weak, generalization trade-off | extra | ✅ Done |
| 8 | Paper and thesis | 15 to 16+ | ⏳ Next |

---

## Phase 1: Problem, literature and novelty (done)

Full document: [docs/phase1-problem-literature-novelty.md](docs/phase1-problem-literature-novelty.md)

- Explained the title, the problem (the long "diagnostic odyssey" for rare disease patients) and objectives.
- Surveyed four families of methods: semantic similarity (Phenomizer, Phen2Disease), likelihood ratio
  (LIRICAL, ClintLR), machine learning / deep learning (Xrare, SHEPHERD, PhenoBrain) and LLMs (RareBench).
  Every listed paper was opened and checked.
- Research gaps: accurate models are hard to explain (G1), explanation quality is rarely measured (G2),
  explanations ignore the HPO tree (G3), symptom independence assumption (G4), simulated vs real patients (G5),
  long tail of diseases (G6).
- Proposed three ideas; **Idea A was chosen on 1 December 2026**.
- Data sources (all free): HPO ontology, `phenotype.hpoa` disease annotations, Phenopacket-store real cases,
  RareBench, Orphadata, Mondo. MIMIC is not needed.

## Phase 2: Novelty check and system design (done)

Full document: [docs/phase2-novelty-check-and-design.md](docs/phase2-novelty-check-and-design.md)

- Wider novelty check: no paper we checked gives symptom-level, ontology-aware explanations for every
  prediction **and** measures their quality. Closest work: FGDD (2025), APDS Shapley regression (IJCAI 2026),
  ZebraMap (2026), O-Shap (2026).
- Research questions: RQ1 accuracy, RQ2 explanation method, RQ3 missing symptoms, RQ4 fair (leakage-free) evaluation.
- Architecture with nine modules:

| # | Module | Job |
| --- | --- | --- |
| M1 | Data loader | HPO tree, disease annotations, patient cases |
| M2 | Leakage-aware splitter | leave-one-paper-out (LOPO), split by publication |
| M3 | Patient simulator | simulated training patients from annotations |
| M4 | Candidate retrieval | IC similarity to all 12,866 diseases, keep top 50 |
| M5 | Pair features | about 15 readable patient-disease features |
| M6 | Re-ranker | LightGBM LambdaRank, returns top 5 |
| M7 | Explainer | symptom-level Shapley + missing expected symptoms |
| M8 | Evaluator | accuracy and explanation metrics |
| M9 | Demo app | Streamlit page |

- Key finding: for 7,021 of 10,345 cases, the disease annotations cite the patient's own paper, so normal
  testing leaks answers. All thesis numbers will use leave-one-paper-out testing.
- Feasibility prototype: [prototypes/phase2_feasibility_proto.py](prototypes/phase2_feasibility_proto.py)
  (rough first script; its numbers were later corrected in Phase 3).

## Phase 3: Data setup (done)

Full document: [docs/phase3-data-setup.md](docs/phase3-data-setup.md)

Built modules M1, M2 and M4 as a tested Python package (`src/rarexai`).

**Data after cleaning**

| Item | Value |
| --- | --- |
| HPO release / annotations | 2026-09-01 / 2026-09-02 |
| Phenopacket-store | 0.1.27 |
| Diseases in knowledge base | 12,866 |
| Clean real patients | **10,345** |
| Diseases among patients | **778** |
| Source papers | 1,729 |

**Publication split** (seed 42, whole papers per part): train 1,191 papers / 7,235 patients,
validation 165 / 1,037, test 373 / 2,073.

**Baseline (information-content similarity, ties share their average rank)**

| Setting | Patients | Top-1 | Top-5 | Top-10 | MRR |
| --- | --- | --- | --- | --- | --- |
| Normal (leaky), all patients | 10,345 | 48.7% | 66.8% | 72.1% | 0.585 |
| **Leave-one-paper-out, all patients (fair)** | 10,345 | **16.7%** | **31.8%** | 37.3% | 0.247 |
| Leave-one-paper-out, test split only | 2,073 | 19.0% | 36.2% | 41.5% | 0.281 |

The fair baseline (16.7% top-1, 31.8% top-5) is the number Phase 4 must beat.
Note: the Phase 2 feasibility numbers (75.8% / 33.0%) were too optimistic because of tie handling;
39% of patients have tied scores.

## Phase 4: Baseline models (done)

Full document: [docs/phase4-baseline-models.md](docs/phase4-baseline-models.md)

Built M3 (patient simulator), M5 (14 readable pair features) and M6 (two rankers) that re-order the top 100
candidates from the Phase 3 retrieval. All numbers below are leave-one-paper-out on the **validation**
papers (1,037 patients, 165 papers). The test split is untouched.

| Model | Top-1 | Top-5 | Top-10 | MRR |
| --- | --- | --- | --- | --- |
| Phase 3 baseline (forward match) | 12.6% | 32.0% | 41.6% | 0.227 |
| Symptom matching, two-way (no learning) | 18.0% | 38.2% | 46.7% | 0.274 |
| Symptom matching, tuned on train (a = 0.9, b = 0) | 17.7% | 36.1% | 45.1% | 0.261 |
| **LightGBM, real train patients** | **29.3%** | **49.8%** | 54.7% | 0.381 |
| LightGBM, simulated patients only | 12.9% | 25.7% | 33.0% | 0.198 |
| LightGBM, real + simulated | 29.7% | 47.8% | 54.2% | 0.379 |

- LightGBM beats the baseline clearly: +16.7 points top-1 (95% interval +9.6 to +22.1), +17.7 top-5
  (+10.5 to +21.7), resampling whole papers. Three training seeds give top-1 of 29.3%, 30.7%, 30.6%.
- The no-learning formula helps less, and the two-way version is not clearly better than the baseline.
- Simulated patients alone did not help (a guess why is in the document; it is untested).
- The correct disease is inside the top 100 candidates for 65.2% of validation patients, which caps what
  re-ranking can reach. The validation intervals are wide (165 papers).
- The model that gets explained in Phase 5 is `models/lgbm_ranker.txt` (real train patients).

## Phase 5: Explainable classifier (done)

Full document: [docs/phase5-explainable-classifier.md](docs/phase5-explainable-classifier.md) ·
worked examples: [docs/phase5-worked-examples.md](docs/phase5-worked-examples.md)

Built M7 (`src/rarexai/explain.py`). For any patient it returns the Phase 4 model's **top 5 diseases**,
and for each disease:

- **Supporting / opposing symptoms**: Shapley values with the patient's own recorded symptoms as the
  players (exact up to 8 symptoms, 100 random orders above that). They add up exactly to
  (score with all symptoms) - (score with none).
- **Why each symptom matches**: found with the HPO tree (same term, the disease lists a broader or more
  specific term, or only a shared parent), with the frequency evidence ("reported in 4 of 6 patients").
- **Unexplained symptoms**: patient symptoms the disease has nothing close to.
- **Missing expected symptoms**: symptoms reported in at least half of the disease's patients that the
  patient lacks, ranked by score change, marked "checked and absent" when the doctor recorded it.

```bash
python scripts/explain_patient.py --case PMID_23086397_Patient_4
python scripts/explain_patient.py --terms HP:0001250,HP:0001263,HP:0000252 --excluded HP:0001252
python scripts/run_phase5.py          # worked examples + sanity checks, about 10 minutes
```

Checks on 100 validation patients: values add up exactly (largest error 0.0000); exact patients take
about 0.2 s, sampled ones about 3 s (up to a minute with 30 symptoms); sampled values are close to
exact ones (median Spearman 0.95) but the strongest symptom differs for 17% of patients.

What the examples showed: the explanations are faithful to the model, and they expose model quirks
(adding a typical symptom can lower the score; 1.15% of annotations have frequency 0 but are treated
as present). **This phase does not measure explanation quality; Phase 6 does.**

## Phase 6: Explanation evaluation (done)

Full document: [docs/phase6-explanation-evaluation.md](docs/phase6-explanation-evaluation.md)

Tested the Phase 5 explanations on 769 validation patients (146 papers, 4 to 20 symptoms; test split untouched)
against occlusion, solo, a model-free similarity breakdown, symptom rarity and random.

- **Faithful to the model:** removing Shapley's top-3 symptoms drops the score 2.50 (random: 1.07). Beats
  random and rarity clearly; beats the model-free similarity breakdown only modestly; loses to simple
  occlusion at k=1 and wins at k=2, 3. The tests are partly circular (same model queries).
- **Signs are right:** removing the most "pulling down" symptom raises the score for 91% of patients (random symptom: 29%).
- **Steady:** rank correlation 0.92 when one symptom is dropped (occlusion 0.79); with 9+ symptoms a second
  random seed picks a different strongest symptom for 1 patient in 4.
- **Negative result:** the ranking of missing expected symptoms is **no better than random** at matching
  symptoms doctors recorded as absent (precision@5 0.18 vs 0.18).
- Not done: human or doctor judgement, readability, LIRICAL comparison. TreeSHAP is reported at feature level only.

```bash
python scripts/run_phase6.py          # about 6 minutes on 4 cores; writes results/phase6_*.csv
```

## Phase 7: Experiments and demo (done)

Full document: [docs/phase7-experiments-and-demo.md](docs/phase7-experiments-and-demo.md)

- **Model fixes did not help** (ignore frequency-0 annotations, shrink small-sample frequencies): validation MRR
  0.378 / 0.369 / 0.365 vs 0.381, not clearly different. By the pre-set rule the final model is the Phase 4 model.
- **Ablations:** looking in both directions (patient to disease and back) is what matters (forward only: top-1 10%).
- **Error analysis:** 35% of validation patients are lost before re-ranking (disease never retrieved, or no symptoms
  left once the paper is hidden).
- **Final test run (once, 2,073 patients, 373 papers):** LightGBM top-1 **35.9%**, top-5 **46.7%**, vs baseline
  19.0% / 36.2% (top-1 gain +16.9 points, interval +9.1 to +27.2). Intervals are wide.
- Missing-symptom list now ordered by frequency (Phase 6: score order no better than random).
- RareBench outside check: not possible at the time (huggingface.co blocked); done later in Phase 7c.

```bash
python scripts/run_phase7.py --stage val      # fixes, ablations, error analysis (validation only)
python scripts/run_phase7.py --stage test     # the single test-split run (refuses to run twice)
streamlit run app/demo.py                     # demo (research prototype, not for diagnosis)
```

## Phase 7b: Accuracy improvement (done)

Full document: [docs/phase7b-accuracy-improvement.md](docs/phase7b-accuracy-improvement.md)

- Tried on validation papers: wider candidate pool (200), 3 new symptom-coverage features, a disease prior,
  settings tuned by paper-grouped cross-validation, and averaging 5 models. **Only the new coverage features
  (and the wider pool) helped**: validation top-1 29.3% to 35.8%, MRR 0.381 to 0.444. The disease prior,
  tuning and averaging gave nothing.
- **Second use of the test split** (the first was Phase 7): top-1 **35.9% to 40.6%**, top-5 **46.7% to 50.5%**
  (paired gain +4.7 points, interval +2.7 to +7.1). Both old and new numbers are reported. Do not run it a third time.
- Explanations still add up exactly (error 3.6e-15) and the Phase 6 checks give the same picture.

```bash
python scripts/run_phase7b.py --stage val      # steps A to F (validation only)
python scripts/run_phase7b.py --stage val2     # tuning and averaging without the prior (validation only)
python scripts/run_phase7b.py --stage test     # second test use (refuses to run twice)
python scripts/run_phase6.py --final           # explanation checks on the new model
```

## Phase 7c: Outside check on RareBench (done)

Full document: [docs/phase7c-rarebench.md](docs/phase7c-rarebench.md)

- 1,122 patients from four public RareBench sets (HMS, LIRICAL, MME, RAMEDIS), nothing tuned. No paper ids, so
  source papers cannot be hidden: numbers are **not comparable** with the strict test and may be optimistic.
- Learned models beat the baseline for top-1 (+4 to +5 points pooled), not clearly for top-5.
- **The Phase 7b model is not better than the Phase 4 model here** (top-1 the same, top-5 -2.5 points); the
  Phase 7b gain did not carry over, mainly because of the 624 RAMEDIS patients. Report both models.

```bash
python scripts/download_rarebench.py
python scripts/run_rarebench.py
```

## Phase 7d: Why RAMEDIS is weak (done)

Full document: [docs/phase7d-generalization.md](docs/phase7d-generalization.md)

- **Cause:** only 17% of RAMEDIS patients have a disease with real training patients; for the rest the learned model
  is no better than the plain baseline (top-5 22% vs 37%). Also: RareBench has no excluded symptoms (removing them from
  our own validation costs 4.5 points top-1).
- Five fixes tried (RAMEDIS split once into dev and held-out halves; rule fixed in advance). Several help RareBench
  (RAMEDIS held-out top-5 30% to 39%) but all lower our own validation MRR (0.444 to 0.32 to 0.43), so **none was adopted**:
  a real generalization versus in-distribution trade-off. Our test split was not used.

```bash
python scripts/run_generalization.py
```

## Phase 8: Paper and thesis (weeks 15 to 16+, planned)

- Thesis chapters and a paper draft from the results tables.

---

## How to run the code

Needs Python 3.10 or newer. The full run takes about 1 minute on one CPU.

```bash
# 1. Set up (once)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Download the data (about 70 MB, saved in data/, not committed to Git)
python scripts/download_data.py

# 3. Clean the data, build the splits, run the baseline (writes results/)
python scripts/prepare_data.py

# 4. Look at one patient (optional)
python scripts/show_one_case.py PMID_23086397_Patient_4

# 5. Phase 4: build features, train the rankers, evaluate on validation papers
#    (several minutes on 4 CPU cores the first time; later runs reuse data/cache/)
python scripts/run_phase4.py

# 6. Phase 5: explain a patient, and run the worked examples and checks
python scripts/explain_patient.py --case PMID_23086397_Patient_4
python scripts/run_phase5.py

# 7. Phase 6: evaluate the explanations on validation patients (about 6 minutes)
python scripts/run_phase6.py

# 8. Phase 7: validation experiments, then the one test run, then the demo
python scripts/run_phase7.py --stage val
python scripts/run_phase7.py --stage test
streamlit run app/demo.py

# 9. Phase 7b: accuracy improvement (validation first, then the second test use)
python scripts/run_phase7b.py --stage val
python scripts/run_phase7b.py --stage val2
python scripts/run_phase7b.py --stage test

# 10. Phase 7c and 7d: outside check on RareBench and the RAMEDIS investigation
python scripts/download_rarebench.py
python scripts/run_rarebench.py
python scripts/run_generalization.py

# 11. Run the tests (should print "33 passed")
pytest -q
```

If newer HPO files have been released since 1 December 2026, your numbers may differ slightly;
the versions used are written to `results/data_summary.csv`.

## Repository layout

```
docs/                  Phase 1 to 7b documents (Markdown)
docs/reports/          Phase 1 report draft and progress summary (Word)
src/rarexai/
  load.py              M1  read hp.obo, phenotype.hpoa, phenopackets; map old HPO IDs; log drops
  split.py             M2  split by publication; remove annotations citing given papers
  retrieve.py          M4  information-content similarity; leave-one-paper-out scoring
  simulate.py          M3  simulated training patients from disease annotations
  features.py          M5  14 readable (patient, disease) features
  rerank.py            M6  two-way symptom matching and LightGBM LambdaRank re-ranker
  metrics.py           top-k, MRR, bootstrap intervals over papers
  explain.py           M7  Shapley values, HPO-tree matching, missing symptoms, plain-English text
  xeval.py             M8  explanation-quality tests (faithfulness, stability, missing symptoms)
  demo_core.py         M9  helpers for the demo
scripts/
  download_data.py     download HPO files and Phenopacket-store
  prepare_data.py      run M1, M2, M4 and write results/ (Phase 3)
  run_phase4.py        features, training, validation evaluation (Phase 4)
  explain_patient.py   explain the top-5 diseases for one patient (Phase 5)
  run_phase5.py        worked examples and sanity checks (Phase 5)
  run_phase6.py        explanation-quality evaluation on validation patients (Phase 6)
  run_generalization.py  RAMEDIS diagnosis and generalization variants (Phase 7d)
  run_rarebench.py     outside check on RareBench (Phase 7c); download_rarebench.py fetches the data
  run_phase7b.py       accuracy improvement: new features, ablation steps, second test use (Phase 7b)
  run_phase7.py        model fixes, ablations, error analysis, final test run (Phase 7)
app/demo.py            Streamlit demo
  show_one_case.py     print one patient's symptoms and top-5 diseases
tests/                 33 unit tests on a tiny hand-made ontology (test_core.py, test_phase4.py, test_phase5.py, test_phase6.py)
models/lgbm_ranker.txt trained LightGBM re-ranker (Phase 4)
results/               Phase 3 and 4 outputs (cleaning log, data summary, split, baseline and model results)
prototypes/            Phase 2 feasibility script
data/                  downloaded data goes here (ignored by Git)
```

| Results file | What it holds |
| --- | --- |
| `cleaning_log.csv` | every cleaning step and how many items were kept or dropped |
| `data_summary.csv` | data versions and sizes |
| `cases_clean.csv` | one row per patient: disease, paper, observed and excluded HPO terms |
| `publication_split.csv` | which paper is in train / val / test |
| `baseline_ranks.csv` | rank of the correct disease for every patient |
| `baseline_metrics.csv` | top-1/5/10 accuracy and MRR, normal vs leave-one-paper-out |
| `phase4_val_metrics.csv` | Phase 4 models on validation papers, with 95% intervals |
| `phase4_val_vs_baseline.csv` | paired gain of each model over the Phase 3 baseline |
| `phase4_val_ranks.csv` | rank of the correct disease per validation patient and model |
| `phase4_tuning_grid.csv`, `phase4_feature_importance.csv`, `phase4_seed_stability.csv` | tuning, what LightGBM relies on, seed check |
| `phase5_examples.json` | the four worked examples as data (every explanation field) |
| `phase7d_*.csv` | Phase 7d: RAMEDIS diagnosis and the generalization variants |
| `rarebench_*.csv` | Outside check on RareBench (Phase 7c) |
| `phase7b_*.csv` | Phase 7b results: steps A to H on validation, tuning, error summary, the second test use (`phase7b_test_metrics.csv`) |
| `phase6_*_final.csv` | Phase 6 checks repeated with the Phase 7b model |
| `phase7_*.csv` | Phase 7 results: model versions, ablations, error analysis, the final test run (`phase7_test_metrics.csv`) |
| `phase6_*.csv` | Phase 6 results: faithfulness, Shapley vs others, opposing-symptom check, stability, missing symptoms, shuffled-model check, TreeSHAP features; `phase6_per_patient.csv` has one row per patient |
| `phase5_sanity.csv`, `phase5_sanity_summary.csv` | adding-up, exact-vs-sampled and timing checks on 100 validation patients |

## Data sources and licences

- HPO ontology and annotations: https://hpo.jax.org (cite the HPO Consortium and the version used).
- Phenopacket-store: https://github.com/monarch-initiative/phenopacket-store (cite Danis et al.).
- Raw data is not stored in this repository; `scripts/download_data.py` fetches it.
