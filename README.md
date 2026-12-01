# Explainable AI-Based Classification of Rare Genetic Disorders Using Clinical Phenotypes and HPO

M.Tech project. Given a patient's symptoms written as Human Phenotype Ontology (HPO) terms, the system
suggests the **5 most likely rare genetic diseases**, and for each one explains **which of the patient's
symptoms support it** and **which expected symptoms are missing**. The project also measures how good
those explanations are.

_Last updated: 1 December 2026 (Phases 1 to 3 done, Phase 4 next)._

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
| 4 | Baseline models (learned re-ranker) | 4 to 6 | ⏳ Next |
| 5 | Explainable classifier (symptom-level Shapley + missing symptoms) | 7 to 9 | Planned |
| 6 | Explanation evaluation | 10 to 12 | Planned |
| 7 | Experiments and demo app | 13 to 14 | Planned |
| 8 | Paper and thesis | 15 to 16+ | Planned |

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

## Phase 4: Baseline models (weeks 4 to 6, next)

- M3: simulate training patients from **train-split annotations only**.
- M5: pair features, including the reverse direction (are the disease's main symptoms in the patient?)
  and excluded symptoms (to break ties).
- M6: train a LightGBM ranker; compare with the Phase 3 baseline under LOPO on the validation split.

## Phase 5: Explainable classifier (weeks 7 to 9, planned)

- M7a: symptom-level Shapley values for every top-5 disease (exact up to 10 symptoms, sampled above).
- M7b: missing expected symptoms (frequency at least 50%), marked "checked and absent" when the doctor recorded it.

## Phase 6: Explanation evaluation (weeks 10 to 12, planned)

- Faithfulness (deletion and insertion), plausibility, readability, stability, and agreement of missing
  symptoms with doctor-recorded excluded terms.
- Compare with feature-level TreeSHAP and LIRICAL likelihood ratios.

## Phase 7: Experiments and demo (weeks 13 to 14, planned)

- Full results tables and figures with bootstrap confidence intervals; RareBench as an external test set.
- M9: Streamlit demo (pick HPO terms, see top-5 diseases with explanations).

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

# 5. Run the tests (should print "6 passed")
pytest -q
```

If newer HPO files have been released since 1 December 2026, your numbers may differ slightly;
the versions used are written to `results/data_summary.csv`.

## Repository layout

```
docs/                  Phase 1, 2 and 3 documents (Markdown)
src/rarexai/
  load.py              M1  read hp.obo, phenotype.hpoa, phenopackets; map old HPO IDs; log drops
  split.py             M2  split by publication; remove annotations citing given papers
  retrieve.py          M4  information-content similarity; leave-one-paper-out scoring
scripts/
  download_data.py     download HPO files and Phenopacket-store
  prepare_data.py      run M1, M2, M4 and write results/
  show_one_case.py     print one patient's symptoms and top-5 diseases
tests/test_core.py     6 unit tests on a tiny hand-made ontology
results/               Phase 3 outputs (cleaning log, data summary, split, baseline ranks and metrics)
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

## Data sources and licences

- HPO ontology and annotations: https://hpo.jax.org (cite the HPO Consortium and the version used).
- Phenopacket-store: https://github.com/monarch-initiative/phenopacket-store (cite Danis et al.).
- Raw data is not stored in this repository; `scripts/download_data.py` fetches it.
