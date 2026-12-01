# Phase 2: Novelty Check and System Design

Dec 1, 2026 · @maheswarareddy

## Novelty check result

Idea A still holds, with one correction. Symptom-level, ontology-aware explanations plus measured explanation quality were not found in any paper we checked. The annotation-leakage problem we found in the feasibility check is already published (three 2026 preprints), so we adopt their fix and cite them; it is not our contribution.

### Closest work found (opened and checked 1 Dec 2026)

| Paper | Per-symptom explanations? | Uses HPO tree in explanations? | Measures explanation quality? | What it means for us |
| --- | --- | --- | --- | --- |
| Song, He, Ren et al. [Association in Facial Phenotype, Gene, Disease (FGDD)](https://arxiv.org/html/2503.22716v1), arXiv 2025 | Yes, SHAP on HPO terms, but shown for one example patient | No | No (checked against literature by hand) | Closest prior idea. We go further: every prediction, hierarchy-aware, with metrics. |
| Alsaidi, Brogueira, Mahlaoui et al. [Shapley Regression for Rare Disease Diagnosis Support: APDS](https://ijcai.org/proceedings/2026/739), IJCAI 2026 | Yes, symptoms and symptom pairs | Not stated | Expert validation only | One disease (APDS) vs controls; we rank thousands of diseases. Cite as related. |
| Islam, Jamal, Alkhathlan et al. [ZebraMap hybrid pipeline with grounded explainability](https://www.mdpi.com/1424-8220/26/11/3582), Sensors 2026 | No, text snippets | No | Yes, including a deletion test | Shows explanation metrics are accepted in this field; we apply them to HPO symptom attributions. |
| Chen, Nguyen, Hu et al. [PhenoSS](https://doi.org/10.1093/jamia/ocag131), JAMIA 2026 | No | Similarity only | No | New strong baseline: models symptom correlations. |
| Zhou, Xiao, Weng [O-Shap: hierarchy-aware Owen values](https://arxiv.org/html/2602.17107v1), arXiv 2026 | Images only | Yes, image segment hierarchy | Yes (AOPC) | Method idea: Owen values with HPO organ-system groups as an optional extension. |
| Ahmed, Galke Poech, Röttger [Observed, Curated, Reused: Observation Bias in Clinical AI Evaluation](https://arxiv.org/pdf/2611.27301), arXiv 2026 | No | No | No | Shows leakage: Resnik MRR 0.84 with the case's paper in HPO, 0.05 without it. Fixes they tried did not restore performance. |
| Jiang, Peng, Teng [Learning to Fuse LLMs with Ontology Rankers](https://arxiv.org/html/2609.02473v1), arXiv 2026 | No (shows matched terms) | No | No | Uses leave-one-publication-out (LOPO) evaluation on Phenopacket-store 0.1.27; Phenomizer Recall@1 drops from 0.448 to 0.122. We use the same protocol. |
| Angulo, Espinos-Morato, Yeste [Annotation-overlap-flagged benchmark](https://www.biorxiv.org/content/10.64898/2026.08.30.748028v1.full), bioRxiv 2026 | No | No | No | Flags overlap per case; 73.1% of their 1,047 cases overlap. Usable as an extra test set. |

Not read (site rate-limited): [Auditing evaluation artifacts and data leakage in LLM systems for rare disease diagnosis](https://arxiv.org/html/2610.33592). Read it before writing the paper.

### Updated contribution statement

1. **Symptom-level, ontology-aware Shapley explanations** for every top-5 prediction, where credit goes to the patient's own recorded symptoms, not to thousands of ancestor features.
2. **"Missing expected symptom" explanations**, checked against the symptoms doctors actually recorded as absent in Phenopacket-store.
3. **A quantitative explanation benchmark** (faithfulness, plausibility, stability) under leakage-free (LOPO) evaluation, comparing our explanations with standard feature-level SHAP and with plain similarity breakdowns.

Honest expectation: Ahmed et al. report that accuracy collapses under leakage-free testing and is hard to recover. Our accuracy may stay modest. The paper's value must come from explanation quality, which is fine because that is the title's focus.

## Problem definition

Given a patient's observed HPO terms (and, if recorded, terms the doctor checked and found absent), return the 5 most likely rare diseases, each with a score, the patient symptoms that support it, and the expected symptoms that are missing.

### Input and output

|  | What it is | Example |
| --- | --- | --- |
| Input 1 | Observed symptoms (HPO IDs) | HP:0001250 Seizure, HP:0001263 Global developmental delay |
| Input 2 (optional) | Excluded symptoms: checked and absent | HP:0000252 Microcephaly (absent) |
| Output | Top-5 diseases (OMIM or Orphanet ID + name), each with: a score; supporting symptoms ranked by contribution; missing expected symptoms ranked by importance | 1. Disease X, score 0.82. Supported by Seizure (+0.31), Developmental delay (+0.22). Missing: Hypotonia (seen in about 90% of patients) |

### Research questions

- **RQ1 (accuracy)**: Does a learned re-ranker on top of ontology similarity rank the correct disease higher than similarity alone and than LIRICAL, on real published cases?
- **RQ2 (explanation method)**: Do symptom-level Shapley explanations (where the players are the patient's own recorded symptoms) give more faithful and more readable explanations than standard feature-level SHAP spread over HPO ancestor terms?
- **RQ3 (missing symptoms)**: Do the "missing expected symptoms" the system lists agree with symptoms doctors actually recorded as absent (excluded terms in Phenopacket-store)?
- **RQ4 (fair evaluation)**: Do the RQ1–RQ3 findings still hold under leave-one-publication-out testing, the leakage-free protocol from recent work (see the novelty check)?

## Architecture

&#91;embedded content: system architecture · 9 modules, offline and online paths\]

The offline path runs once to build the knowledge base and train the re-ranker. The online path runs for each patient. M2 feeds clean, leakage-free test cases to the evaluator.

## Module-by-module design

The system has nine modules. Modules 1–6 make the prediction, module 7 explains it, module 8 evaluates, and module 9 is the demo.

| # | Module | What it does (simple English) | Input → Output |
| --- | --- | --- | --- |
| M1 | Data loader | Reads the HPO tree, disease annotations and Phenopacket cases into Python objects. Precomputes each term's ancestors and its information content (IC: rarer terms get higher values). | `hp.obo`, `phenotype.hpoa`, phenopacket JSON → term table, disease profiles, case list |
| M2 | Leakage-aware splitter | Leave-one-publication-out (LOPO): when testing cases from a paper, removes every annotation row that cites that paper, for all diseases. Splits cases by publication so no paper is on both sides of a split. | cases + annotations → clean test sets |
| M3 | Patient simulator | Makes training patients: picks a disease, samples its symptoms by their frequency, replaces some with a more general parent term, adds a few random noise terms, and samples a few excluded terms. | disease profiles → about 100,000 simulated patients |
| M4 | Candidate retrieval | Fast IC-similarity score against all 12,866 diseases; keeps the top 50. This is the baseline in the feasibility check. | patient terms → 50 candidate diseases |
| M5 | Pair feature builder | For each (patient, candidate disease) pair, computes about 15 readable features: similarity in both directions, number of exact matches, frequency-weighted match, number of very frequent disease symptoms the patient lacks, number of excluded terms the disease expects, and so on. | patient + candidate → feature row |
| M6 | Re-ranker | A LightGBM ranking model (LambdaRank) trained on simulated patients learns how to combine the features. Re-scores the 50 candidates and returns the top 5. Because it learns on features, not disease IDs, it works for diseases with no training cases. | 50 feature rows → top-5 diseases with scores |
| M7 | Explainer | (a) Symptom-level Shapley values: how much each of the patient's own recorded symptoms raised or lowered the score of each top-5 disease. (b) Missing expected symptoms: the disease's frequent symptoms that no patient term covers, ranked by how much adding them would raise the score. | patient + disease + model → supporting and missing symptom lists |
| M8 | Evaluator | Accuracy metrics, explanation metrics, baseline comparison, tables and plots. | predictions + explanations → results tables and figures |
| M9 | Demo app | Streamlit page: type or pick HPO terms, see top-5 diseases with explanations. | user input → web page |

### Key method: symptom-level Shapley values (M7a)

The "players" are the patient's own recorded symptoms, not the thousands of HPO ancestor features. For disease *d* and a subset *S* of the patient's symptoms, *v(S)* is the re-ranker's score for *d* using only the symptoms in *S*. Symptom *i*'s contribution is its average added value over all orders:

```latex
\phi_i(d) = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!\,(|N|-|S|-1)!}{|N|!}\,\bigl[v_d(S \cup \{i\}) - v_d(S)\bigr]
```

With up to 10 symptoms this is computed exactly (1,024 subsets); with more, it is estimated from about 200 random orderings. Because ancestor terms enter and leave together with their recorded symptom, credit never leaks onto general terms like "Abnormality of the nervous system". This is the "ontology-aware" part.

### Key method: missing expected symptoms (M7b)

For each top-5 disease, list annotated symptoms with frequency of at least 50% where no patient term is the same term, a descendant, or a direct parent. Rank them by the score gain from adding the symptom, v(S ∪ {t}) − v(S). If the doctor recorded the symptom as excluded, mark it "checked and absent" instead.

## Feasibility check (run on 1 Dec 2026)

The data downloads and a simple baseline runs on all 10,345 usable real cases in about 4 milliseconds per patient, so the project is feasible on a laptop. These are early sanity-check numbers, not your results.

### What the real files contain

| Item | Count |
| --- | --- |
| HPO release used | 2026-09-01 (`hp.obo`), annotations 2026-09-02 (`phenotype.hpoa`) |
| Live HPO terms / under "Phenotypic abnormality" | 19,894 / 19,178 |
| Diseases with phenotype annotations | 12,866 (OMIM rows 152,140; Orphanet 116,471; DECIPHER 294) |
| HPO terms per disease | median 15, mean 20.8, max 231 |
| Annotations with a frequency value | 80.6% |
| "NOT" (absent) annotations | 726 rows |
| Phenopacket-store release | 0.1.27: 10,377 cases, 780 OMIM diseases, 445 diseases with 5 or more cases |
| Observed / excluded terms per case | median 7 / median 7; 87% of cases list at least one excluded term |

Note: disease IDs in `phenotype.hpoa` use the prefix `OMIM:` (not `MIM:`), and the `purl.obolibrary.org` links were blocked from our test machine; the GitHub release links worked: `https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/phenotype.hpoa` and `.../hp.obo`.

### Baseline: information-content similarity (Phenomizer-style)

| Test set | Top-1 | Top-5 | Top-10 | MRR |
| --- | --- | --- | --- | --- |
| 300 simulated patients (sanity check) | 69.0% | 82.0% | 84.7% | not computed |
| 10,345 real cases, standard evaluation | 75.8% | 79.6% | 81.7% | 0.778 |
| Same real cases, own-paper annotations removed | 33.0% | 40.4% | 44.1% | 0.368 |

**Correction (Phase 3).** The numbers in this table are too optimistic. When several diseases got exactly the same score, this quick script gave the correct disease the best place among them. 39% of cases have such ties. The Phase 3 code shares tied places fairly and removes the paper's annotations from all diseases. With those fixes, top-1 is 48.7% in the normal setting and 16.7% under leave-one-paper-out. See the Phase 3 document.

**Important finding.** For 7,021 of 10,345 cases, the disease's HPO annotations cite the same publication the patient case came from. The annotations were partly built from these patients, so testing on them is partly testing on training data. Removing those annotation rows (only for the correct disease, only for that case) cuts top-1 accuracy from 75.8% to 33.0%. Your evaluation must use a leakage-free setting. This problem is already published (Ahmed et al. 2026; Jiang et al. 2026), so we adopt their stricter leave-one-publication-out protocol and cite them rather than claim it.

Prototype script: proto.py.

## Evaluation plan

All numbers in the thesis come from leakage-free (LOPO) testing on real cases. Simulated patients are only for training and quick checks.

### Test data

| Set | Size | Use |
| --- | --- | --- |
| Phenopacket-store 0.1.27 | 10,377 cases, 780 diseases | Main test set, LOPO by publication |
| RareBench (RAMEDIS, MME, HMS, LIRICAL subsets) | 1,122 cases | External test, different sources |
| Validation split | about 10% of publications, held out | Tune the re-ranker and Shapley settings |

### Baselines

| Baseline | Why |
| --- | --- |
| IC similarity (M4 alone, Phenomizer-style) | Shows what the re-ranker adds |
| LIRICAL 2.4.1, phenotype-only mode | Standard explainable tool; per-term likelihood ratios to compare explanations with |
| PhenoSS | Newest similarity method found (JAMIA 2026); include if its code runs |
| Feature-level TreeSHAP on our own model | The "standard XAI" explanation our symptom-level method must beat |

### Accuracy metrics (RQ1)

Top-1, top-5, top-10 accuracy and mean reciprocal rank (MRR = average of 1/rank of the correct disease). Report 95% confidence intervals by bootstrap over publications, and a paired test (Wilcoxon) against each baseline.

### Explanation metrics (RQ2, RQ3)

| Metric | How it is measured | Good means |
| --- | --- | --- |
| Faithfulness: deletion | Remove the top-k symptoms the explanation ranks highest (k = 1, 2, 3); measure how far the predicted disease's score drops. Compare with removing k random symptoms. | Bigger drop than random |
| Faithfulness: insertion | Start with no symptoms, add them in explanation order; area under the score curve. | Score rises fast |
| Plausibility | Share of the top-3 supporting symptoms that are annotated as frequent (≥ 50%) for that disease in HPO or Orphanet. | High share |
| Readability | Share of explanation weight on the patient's own recorded terms vs general ancestor terms. Ours is 100% by design; this exposes how scattered feature-level SHAP is. | High share |
| Stability | Add or drop one low-weight symptom; rank correlation (Spearman) between the two explanations. | Close to 1 |
| Missing-symptom agreement (RQ3) | Of the "missing expected" symptoms listed for the correct disease, how many did the doctors record as excluded? Precision and recall against excluded terms. | Higher than a frequency-only list |

Optional if time allows: a small review by 2–3 clinicians or genetics students rating 20 explanations on a 1–5 scale.

## Code plan

One Python package, built in the order below. Each step produces something you can run and check before moving on.

### Folder layout

```
rare-xai/
  data/              raw downloads (not in Git): hp.obo, phenotype.hpoa, phenopackets/
  src/rarexai/
    load.py          M1  ontology, annotations, phenopackets
    split.py         M2  leave-one-publication-out splits
    simulate.py      M3  simulated training patients
    retrieve.py      M4  IC similarity, top-50 candidates
    features.py      M5  pair features
    rerank.py        M6  LightGBM ranker: train, save, predict
    explain.py       M7  symptom Shapley + missing symptoms
    evaluate.py      M8  accuracy and explanation metrics
  app/streamlit_app.py   M9  demo
  notebooks/         exploration and figures
  results/           tables (CSV) and figures (PNG)
  tests/             small unit tests (pytest)
  requirements.txt
  README.md
```

### Build order

1. **Setup**: install Python 3.11, VS Code, Git; create the folder and a virtual environment; `pip install pandas numpy scipy scikit-learn lightgbm shap pyhpo streamlit matplotlib pytest`.
2. **M1 + M4**: load the data and reproduce the feasibility baseline (top-1 75.8% standard). This proves your loader works.
3. **M2**: add LOPO and confirm the baseline drops sharply, in line with the published papers.
4. **M3 + M5 + M6**: simulate patients, build features, train the re-ranker; compare with the baseline under LOPO.
5. **M7**: symptom-level Shapley and missing symptoms; check by hand on 10 cases that explanations make sense.
6. **M8**: all metrics, baselines (LIRICAL, feature-level SHAP), tables and plots.
7. **M9**: Streamlit demo.
8. **Write-up**: thesis chapters and paper draft from the results tables.

The feasibility script (proto.py) already covers a rough M1 + M4 and a simple leakage check, and will be cleaned up as the starting point in Phase 3.

## Timeline (flexible)

The core plan takes about 16 weeks of part-time work. Tell me how many months you have and I will fix real dates.

1. **Weeks 1–2**: setup, M1 + M4, reproduce the baseline.
2. **Weeks 3–4**: M2 (LOPO), read the leakage papers fully.
3. **Weeks 5–7**: M3, M5, M6 re-ranker.
4. **Weeks 8–10**: M7 explanations (the core contribution).
5. **Weeks 11–13**: M8 evaluation, baselines, tables and figures.
6. **Week 14**: M9 demo app.
7. **Weeks 15–16**: thesis report and paper draft.

If time is short (under 3 months), drop the re-ranker (use M4 scores directly, which still allows symptom-level Shapley), the demo app and PhenoSS. Keep M7 and the explanation metrics, because they are the contribution.
