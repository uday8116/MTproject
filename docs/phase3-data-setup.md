# Phase 3: Data Setup

Dec 1, 2026 · @maheswarareddy

## What was built and how to run it

Phase 3 is done. The code downloads the real data, cleans it, splits it by paper, and runs the baseline. All 6 unit tests pass, and the full run takes about 1 minute on one CPU.

Download: rare-xai.zip (the same files are also in the rare-xai folder).

### Run it on your laptop

1. Install Python 3.10 or newer from python.org (tick "Add Python to PATH" on Windows).
2. Unzip `rare-xai.zip` and open the folder in VS Code.
3. Open a terminal in that folder and create a private environment for the project:
   - `python -m venv .venv`
   - Windows: `.venv\Scripts\activate`; Mac/Linux: `source .venv/bin/activate`
   - `pip install -r requirements.txt`
4. Download the data (about 70 MB): `python scripts/download_data.py`
5. Clean, split and run the baseline: `python scripts/prepare_data.py`
6. Look at one patient: `python scripts/show_one_case.py PMID_23086397_Patient_4`
7. Run the tests: `pytest -q` (should print `6 passed`).

The zip already holds our `results/` files, so you can compare your numbers with ours. If the HPO team has released newer files since 1 Dec 2026, your numbers will be slightly different. That is normal: write down the versions printed in `data_summary.csv`.

## The clean data

After cleaning, the knowledge base has 12,866 diseases and the test material has 10,345 real patients with 778 diseases from 1,729 papers. Very little had to be dropped.

### Versions used

| Item | Value |
| --- | --- |
| HPO (`hp.obo`) | release 2026-09-01 |
| Annotations (`phenotype.hpoa`) | 2026-09-02 |
| Phenopacket-store | 0.1.27 |
| Phenotype terms in HPO (under "Phenotypic abnormality") | 19,145 |

### What cleaning kept and dropped

| Step | Count |
| --- | --- |
| Annotation rows in file | 286,651 |
| Rows about phenotypes (aspect P) | 268,905 |
| Dropped: term outside "Phenotypic abnormality" | 2 |
| Dropped: obsolete term with no replacement | 0 |
| **Clean annotation rows kept** | **268,903** (12,866 diseases) |
| Phenopacket files found | 10,377 |
| Dropped: disease has no HPO annotations | 29 |
| Dropped: no observed symptoms | 3 |
| **Clean patient cases kept** | **10,345** |

Other checks: every file has exactly one disease and one source paper, and no patient symptom had to be dropped. Old or alternative HPO IDs are mapped to current ones automatically.

### The patients

| Item | Value |
| --- | --- |
| Median observed symptoms per patient | 7 |
| Median excluded (checked and absent) symptoms per patient | 7 |
| Patients with at least one excluded symptom | 9,000 (87%) |

The excluded symptoms are what we will use later to check the "missing expected symptoms" explanations (RQ3).

## The leave-one-paper-out split

Whenever we test on a patient, the system must not have seen the patient's paper. The code makes sure of this in two ways.

**Why this matters.** The HPO team builds disease profiles partly by reading published case reports. Phenopacket-store patients come from those same case reports. If we test on them without care, the system is partly being asked about symptoms it copied from that very patient. It is like giving a student the exam answers as study notes.

**1. Leave one paper out when testing.** When a patient from paper P is tested, every annotation row that cites P is hidden, for every disease. For 2,023 patients, their disease's annotations came only from their own paper, so the disease has nothing left to match. This is realistic: it is what a newly described disease looks like.

**2. Split whole papers into train, validation and test.** This is needed from Phase 4 on, when the model learns. Papers, not patients, are shuffled with a fixed seed (42) so the split can be repeated:

| Part | Papers | Patients | Used for |
| --- | --- | --- | --- |
| Train | 1,191 | 7,235 | training the re-ranker (Phase 4) |
| Validation | 165 | 1,037 | tuning settings |
| Test | 373 | 2,073 | final numbers only, touched once at the end |

The list is saved in `results/publication_split.csv`. Never move a paper between parts after you have seen test results.

## Baseline results

Under fair leave-one-paper-out testing, the simple similarity baseline puts the correct disease first for 16.7% of patients and in the top 5 for 31.8%. In the normal (leaky) setting it looks almost three times better. This is the starting point your method must beat in Phase 4.

| Setting | Patients | Top-1 | Top-5 | Top-10 | MRR |
| --- | --- | --- | --- | --- | --- |
| Normal (leaky), all patients | 10,345 | 48.7% | 66.8% | 72.1% | 0.585 |
| Leave-one-paper-out, all patients | 10,345 | 16.7% | 31.8% | 37.3% | 0.247 |
| Leave-one-paper-out, test split only | 2,073 | 19.0% | 36.2% | 41.5% | 0.281 |

Top-k = share of patients whose correct disease is in the first k places out of 12,866. MRR (mean reciprocal rank) = the average of 1 / rank, so rank 1 gives 1.0, rank 2 gives 0.5, and so on.

### What these numbers mean

- **The drop is expected and matches published work.** Jiang et al. (2026) report the same kind of drop for a similar method (Recall@1 from 0.448 to 0.122). Our numbers are not identical because the method details differ.
- **Ties are common.** For 39% of patients (in a 400-patient sample), several diseases got exactly the same score, because every one of the patient's symptoms matched all of them equally. The code shares tied places fairly (two diseases tied for first both get rank 1.5). This is why these numbers are lower than the quick check in the Phase 2 document, which wrongly gave the correct disease the best place among ties. The Phase 2 document now has a correction note.
- **Why ties point to your Phase 4 work.** The baseline only asks "are the patient's symptoms found in the disease?" It never asks "are the disease's main symptoms found in the patient?" or "did the doctor say a symptom is absent?" The re-ranker's features add exactly these questions.
- **The test split is slightly easier than all patients** (19.0% vs 16.7% top-1). This is chance from which papers landed in test. It is one reason to always report confidence intervals later.

Per-patient ranks are in `results/baseline_ranks.csv` for your own plots.

## Code walkthrough

Three source files do the work; three small scripts run them. Read them in this order.

### `src/rarexai/load.py` (M1)

- **`Ontology`** reads `hp.obo` line by line. For each `[Term]` it stores the name, the parents (`is_a` lines), alternative IDs, and whether it is obsolete. `ancestors(term)` walks up the parents and remembers the answer (`lru_cache`) so it is fast the second time. `current_id(term)` turns old or alternative IDs into today's ID.
- **`parse_frequency`** turns the frequency column into a number: an HPO frequency term like "Very frequent" becomes 0.895 (middle of 80–99%), "3/4" becomes 0.75, "25%" becomes 0.25, and empty means unknown.
- **`load_annotations`** keeps only phenotype rows (aspect P), maps term IDs to current ones, drops anything outside "Phenotypic abnormality", and marks "NOT" rows as `negated`.
- **`load_cases`** opens every phenopacket JSON file and pulls out the disease, the source paper (PMID), observed symptoms, and excluded symptoms. It drops unusable cases and counts every drop in the `CleaningLog`.

### `src/rarexai/split.py` (M2)

- **`publication_split`** shuffles papers with a fixed seed and assigns them to train (70% of patients), validation (10%) and test (20%).
- **`annotations_without(annotations, pmids)`** removes rows citing those papers. Phase 4 will use it so training never sees validation or test papers.

### `src/rarexai/retrieve.py` (M4)

- **`KnowledgeBase`** builds a big yes/no table (diseases × terms): yes if the disease has the term or any more specific term below it. It also computes each term's information content (IC):

```latex
IC(t) = -\log\frac{\text{diseases having } t \text{ or a child of } t \; + 1}{\text{all diseases} + 1}
```

- **`score_all(terms, hide_reference=None)`** scores every disease: for each patient symptom, take the highest IC among its ancestors that the disease also has, then average over symptoms. With `hide_reference="PMID:..."`, it recomputes the diseases that cite that paper as if the paper did not exist.
- **`rank_of`** finds where the correct disease landed, sharing tied places fairly.

### Scripts

| Script | What it does |
| --- | --- |
| `scripts/download_data.py` | Downloads `hp.obo`, `phenotype.hpoa` and all phenopackets from GitHub release links. Skips files you already have. |
| `scripts/prepare_data.py` | Runs M1, M2 and M4 on everything and writes all `results/` files. |
| `scripts/show_one_case.py` | Prints one patient's symptoms and top 5 diseases in both settings. |
| `tests/test_core.py` | Six tests on a tiny made-up ontology (7 terms, 3 diseases), so you can see each function work on data small enough to check by hand. |

Simplification to mention in your thesis: IC values are computed once from all annotations, not recomputed for every hidden paper. Hiding one paper changes disease counts very little, so the effect should be small. You can test this later if a reviewer asks.

## Next: Phase 4 (weeks 4–7)

Phase 4 builds the learned re-ranker: simulate training patients from train-split annotations only (M3), compute pair features including the reverse direction and excluded symptoms (M5), train LightGBM (M6), and compare it with this baseline under leave-one-paper-out testing on the validation split.

Your homework before Phase 4:

- [ ] Run the four commands in section 1 on your own laptop and check that your numbers match ours (or note the new data versions)
- [ ] Run `show_one_case.py` on 3–4 patients and read their symptoms and top 5
- [ ] Tell me how many months you have left so the timeline gets real dates
