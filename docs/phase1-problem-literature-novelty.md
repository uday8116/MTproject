# Phase 1: XAI Rare Disease Classification with HPO

Nov 26, 2026 · @maheswarareddy

## 1. Understanding the project

Your system takes a patient's list of symptoms, written as standard HPO terms, and predicts which rare genetic disease they most likely have, ranked, with a clear explanation of why each disease was suggested.

### The title, word by word

| Words in the title | Simple meaning |
| --- | --- |
| Rare genetic disorders | Diseases caused by changes in genes that affect few people each. There are thousands of them, so most doctors have seen only a few. |
| Clinical phenotypes | What a doctor can observe in the patient: signs, symptoms, test findings. For example "seizures", "short stature", "cleft palate". |
| Human Phenotype Ontology (HPO) | A standard dictionary of about 18,000+ phenotype terms, each with an ID like HP:0001250 (Seizure). Terms are arranged as a tree from general to specific, so "Focal seizure" is a child of "Seizure". |
| Classification | Given the input (a set of HPO terms), output a label (a disease), or a ranked list of likely diseases. |
| Explainable AI (XAI) | The model also shows its reasons, for example "these 3 symptoms point strongly to Disease X, and this expected symptom is missing". |

### The problem

- Patients with rare diseases often wait years for a correct diagnosis (the "diagnostic odyssey"), partly because each disease is rare and symptoms overlap.
- Patients only show some of a disease's typical features, and doctors record them inconsistently.
- Many diseases have very few known patient cases, so ordinary machine learning has little training data per disease.
- Doctors will not trust a black-box answer. A suggestion must come with reasons they can check.

### Objectives

1. Build a pipeline that turns a patient's HPO terms into a ranked list of candidate rare diseases.
2. Use the HPO tree structure (parent and child terms) so that related but not identical symptoms still count as evidence.
3. Explain each prediction in terms a clinician understands: which observed symptoms supported it, which expected symptoms were absent.
4. Evaluate honestly on real, published patient cases (not only on simulated patients), and compare against existing published tools.
5. Measure explanation quality, not just accuracy.

### How the system works (big picture)

1. **Input**: a patient's phenotype list as HPO IDs, for example HP:0001250 (Seizure), HP:0001263 (Global developmental delay).
2. **Knowledge base**: the official HPO disease annotation file, which lists the typical HPO terms (and often how frequent each one is) for every OMIM and Orphanet disease.
3. **Feature step**: the patient's terms are expanded up the HPO tree and turned into numbers the model can use (for example, semantic similarity scores to each disease, or a vector of term presence).
4. **Model**: a classifier or ranking model scores every disease. Training uses simulated patients generated from the annotations plus real cases where available.
5. **Explanation**: for the top diseases, the system shows the contribution of each patient symptom (for example with SHAP values or a direct term-matching breakdown).
6. **Output**: a top-10 ranked list of diseases with their scores and explanations.

The exact novelty to add on top of this pipeline is discussed in section 4.

## 2. Literature survey

Existing work falls into four families: semantic-similarity ranking, probabilistic (likelihood-ratio) ranking, machine learning / deep learning, and large language models. Every paper below was opened and checked on 26 Nov 2026; numbers are copied only as the authors state them.

### The four families in plain words

- **Semantic similarity** (Phenomizer, Phen2Disease): measure how close the patient's terms are to each disease's terms in the HPO tree, using "information content" (rare, specific terms count more). Simple and explainable, but ignores how frequent each symptom is and learns nothing from data.
- **Likelihood ratio** (LIRICAL, ClintLR): for each symptom, ask "how much more likely is this symptom if the patient has disease X than if not?" and multiply. Naturally explainable (each symptom's ratio is visible) but assumes symptoms are independent.
- **Machine learning / deep learning** (Xrare, 3ASC, SHEPHERD, PhenoBrain): learn from simulated or real patients. Often more accurate, but harder to explain.
- **Large language models** (RareBench, GPT-4 phenopacket study): give the symptoms to an LLM as text. Easy to use, but current accuracy is below dedicated tools and explanations are not grounded.

### Key papers (verified)

| Year | Paper | Family | What they did and reported | Limitation that matters to you |
| --- | --- | --- | --- | --- |
| 2009 | Köhler, Schulz, Krawitz et al. [Clinical Diagnostics in Human Genetics with Semantic Similarity Searches in Ontologies](https://pmc.ncbi.nlm.nih.gov/articles/PMC2756558) (Phenomizer). Am J Hum Genet 85(4). DOI 10.1016/j.ajhg.2009.09.003 | Semantic similarity | Ranks diseases by information-content similarity with p-values. Tested on simulated patients (44 syndromes, 100 each, with noise) against 4,813 OMIM diseases; beat a simple feature-vector method. | Simulated patients only; treats symptoms as independent; no use of frequencies. |
| 2019 | Li, Zhao, Bustamante et al. [Xrare](https://www.nature.com/articles/s41436-019-0439-8). Genetics in Medicine 21. DOI 10.1038/s41436-019-0439-8 | ML (XGBoost) | Gradient boosting with a phenotype similarity score (ERIC) plus genetic evidence; authors report 10–40% better than alternatives. | Needs variant data; phenotype part is a single similarity feature, so the explanation of the phenotype match is shallow. |
| 2020 | Robinson, Ravanmehr, Jacobsen et al. [Interpretable Clinical Genomics with a Likelihood Ratio Paradigm](https://pmc.ncbi.nlm.nih.gov/articles/PMC7477017) (LIRICAL). Am J Hum Genet 107(3). DOI 10.1016/j.ajhg.2020.06.021 | Likelihood ratio | Correct diagnosis in top 3 for 92.9% of 384 case reports (with simulated exomes). Explanation = each term's likelihood ratio. | Authors state the independence assumption is "almost never true", most annotations lack frequencies, and all diseases get equal prior probability. |
| 2022 | Jacobsen, Kelly, Cipriani et al. [Phenotype-driven approaches to enhance variant prioritization and diagnosis of rare disease](https://escholarship.org/content/qt8kd623tv/qt8kd623tv.pdf). Human Mutation 43(8). DOI 10.1002/humu.24380 | Review + benchmark | Review of HPO-based tools. Exomiser ranked 82.6% of 4,877 100,000 Genomes Project diagnoses at top 1 (with genome data). | Shows that strong results depend on having sequencing data; phenotype-only ranking is much harder. |
| 2023 | Zhai, Huang, Shen et al. [Phen2Disease](https://pesquisa.bvsalud.org/sms/resource/pt/mdl-37248747). Brief Bioinform 24(4) ([preprint](https://www.biorxiv.org/content/10.1101/2022.12.02.518845.full.pdf)) | Semantic similarity | Bidirectional (patient→disease and disease→patient) similarity. Six real cohorts (2,051 cases); top-1 disease 28.91% on cohort 1. Better than LIRICAL, Phrank and others, especially with few HPO terms. | Phenotype-only and unsupervised; no learning, no explanation beyond the score. |
| 2024 | Chen, Mao, Guo et al. [RareBench: Can LLMs Serve as Rare Diseases Specialists?](https://arxiv.org/abs/2402.06341v2) arXiv (dataset card says KDD 2024) | LLM + benchmark | Benchmark of LLMs on rare disease tasks; releases public HPO-coded patient sets. | LLM explanations are free text, not tied to the ontology. |
| 2024 | Reese, Chimirri, Danis, Robinson et al. [GPT-4 on phenopacket-store cases](https://medrxiv.org/content/10.1101/2024.07.22.24310816v1.full). medRxiv, DOI 10.1101/2024.07.22.24310816. *Title and full author list not visible in the copy we read.* | LLM | GPT-4 on 5,264 phenopacket cases: correct diagnosis top-1 19.2%, top-10 32.5%. | Preprint; shows LLMs alone are weak on this task. |
| 2024 | Danis, Bamshad, Bridges et al. [A corpus of GA4GH Phenopackets](https://medrxiv.org/content/10.1101/2024.05.29.24308104.full.pdf). medRxiv; the Phenopacket-store site cites it as HGG Advances 2025 | Dataset | 4,916 real case phenopackets, 277 diseases, 236 genes, 605 publications (v0.1.12). | Literature cases only; some diseases have very few cases. |
| 2024 | Gargano, Matentzoglu, Coleman et al. [The Human Phenotype Ontology in 2024: phenotypes around the world](https://discovery.ucl.ac.uk/id/eprint/10189754/1/The%20Human%20Phenotype%20Ontology%20in%202024%20phenotypes%20around%20the%20world.pdf). Nucleic Acids Res 52. DOI 10.1093/nar/gkad1005 | Resource | 2,239 new terms and 49,235 new annotations since the previous report; translations in 10 languages. | The paper to cite for HPO itself. |
| 2024 | Kim et al. (authors not confirmed) [Explicable prioritization of genetic variants… (3ASC)](https://humgenomics.biomedcentral.com/articles/10.1186/s40246-024-00595-8). Human Genomics 18:28 | ML + rules | Random forest over ACMG score, symptom similarity and deep score; 5,055 Korean exomes; top-10 recall 93.7% vs Exomiser 81.4%. | Needs exome data; single lab; explanation is at variant level. |
| 2024 | Beckwith, Danis, Bridges et al. [Leveraging clinical intuition to improve accuracy of phenotype-driven prioritization](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11843448/) (ClintLR). DOI 10.1016/j.gim.2024.101292 | Likelihood ratio | Lets the doctor boost a disease group (via Mondo) inside LIRICAL; 787 phenopackets; significant rank improvement. | Wrong intuition hurts; still keeps LIRICAL's independence assumption. |
| 2025 | Alsentzer, Li, Kobren et al. [SHEPHERD: few-shot learning for phenotype-driven diagnosis](https://zitniklab.hms.harvard.edu/projects/SHEPHERD). npj Digital Medicine ([preprint](https://medrxiv.org/content/10.1101/2022.12.07.22283238v3.full)) | Deep learning (graph) | Trained only on simulated patients; on 465 UDN patients, causal gene found in 40%, average rank 3.52. | Heavy graph model; UDN data not public; explanations are not its focus. |
| 2025 | Mao, Huang, Jin et al. [A phenotype-based AI pipeline outperforms human experts… (PhenoBrain)](https://ora.ox.ac.uk/objects/uuid:7f0e0809-86d0-4014-ac56-7773a2559476). npj Digital Medicine 8:68. DOI 10.1038/s41746-025-01452-1 | ML ensemble | 2,271 cases, 431 diseases; top-10 recall 0.654 on 1,936 test cases, beat 13 methods. | Ensemble of five models; explanation of each prediction is not the main output. |
| 2026 | Shyr, Hu, Tinker et al. [RARE-PHENIX: end-to-end rare disease phenotyping from clinical notes](https://arxiv.org/html/2602.20324). arXiv | LLM (phenotype extraction) | Extracts HPO terms from notes; 2,671 UDN patients for training. | About getting HPO terms, not classifying diseases; complementary. |

**Found but not verified** (the page would not load for us, so do not cite these until you open them yourself): Phen2Gene ([PubMed 32500119](https://pubmed.ncbi.nlm.nih.gov/32500119/)), and "Systematic benchmarking demonstrates large language models have not reached the diagnostic accuracy of traditional rare-disease decision support tools" ([PMC11302616](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11302616/)). Both look important; read them in Phase 2.

## 3. Research gaps (honestly stated)

These gaps come from the papers in section 2, mostly from limitations the authors themselves state. This was a focused search, not a full systematic review, so before writing "no prior work does X" in a paper, you must do a deeper search in Phase 2 (Google Scholar, PubMed, Semantic Scholar) for each gap.

| # | Gap | Evidence |
| --- | --- | --- |
| G1 | **Accurate models are hard to explain; explainable ones are simpler.** LIRICAL and Phenomizer explain well but use fixed formulas. Learned models (Xrare, SHEPHERD, PhenoBrain) are stronger but explanation is not their main output. | Method descriptions in section 2. |
| G2 | **Explanation quality is rarely measured.** The papers we checked report ranking accuracy (top-k, rank) but we found no number measuring whether the explanation is correct or useful. | None of the verified papers reports an explanation metric. To be confirmed by a deeper search. |
| G3 | **Explanations ignore the HPO tree.** If a model uses each HPO term and its ancestors as separate features, a standard tool like SHAP splits the credit across "Seizure", "Abnormality of the nervous system" and so on, which a doctor cannot read. We did not find a method that maps credit back to the patient's own recorded symptoms. | A known property of SHAP with correlated features; specific prior work on HPO needs checking in Phase 2. |
| G4 | **Independence assumption.** Likelihood-ratio and similarity methods treat symptoms as independent. | Stated by LIRICAL authors ("almost never true") and Phenomizer authors. |
| G5 | **Simulated vs real patients.** Many methods are trained and often tested on simulated patients. Large public real-case sets (Phenopacket-store: 4,916 cases; RareBench) only appeared in 2024, so few learned models have been tested on them. | Phenomizer and SHEPHERD training setups; dataset dates. |
| G6 | **Long tail of diseases.** Most diseases have very few cases (Phenopacket-store: median 7 individuals per disease; in the UDN cohort 83% of diseases appear once). | Danis et al. 2024; SHEPHERD page. |

Gaps you should not claim: "nobody has used machine learning for this" (false), "nobody has used HPO for explanation" (LIRICAL does), or "LLMs cannot do this" (they can, just less accurately in published tests).

## 4. Novelty ideas and recommended contribution

Recommendation: **Idea A**, an ontology-aware explainable classifier with a measurable explanation-quality evaluation. It targets gaps G1, G2, G3 and G5, needs only a laptop and public data, and its contribution can be stated without overclaiming.

|  | Idea A (recommended) | Idea B | Idea C |
| --- | --- | --- | --- |
| Name | Ontology-aware explanations + explanation evaluation | Learned likelihood-ratio model | Two-level (disease group → disease) classifier |
| Core idea | Train a fast, accurate model (gradient boosting or logistic regression) on HPO features that include ancestor terms. Then fold the SHAP credit of every ancestor feature back onto the patient's own recorded symptoms, and list important expected symptoms that are missing. Measure explanation quality with numbers. | Compute LIRICAL-style log likelihood ratios per term, then learn weights for them (and for common term pairs) with logistic regression. The weights stay readable, and the model can partly undo the independence assumption. | First predict the disease family (using Mondo or Orphanet groups), then the exact disease inside it. Explain both levels. |
| Gaps addressed | G1, G2, G3, G5 | G1, G4 | G6, G1 |
| Difficulty | Medium | Medium | Medium to hard (group mapping is messy) |
| Risk | Accuracy may not beat the best tools; the contribution is the explanation, so this is acceptable. | May only match LIRICAL. | Group labels across OMIM/Orphanet/Mondo need careful mapping. |

### What Idea A would contribute (draft claims for the paper)

1. **An ontology-aware explanation method**: per-symptom contributions that respect the HPO tree, shown to the user in terms of their own recorded symptoms, plus "expected but absent" features from the annotation frequencies.
2. **An explanation-quality evaluation** for phenotype-based diagnosis, using measurable tests:
   - *Faithfulness (deletion test)*: remove the top-k symptoms the explanation says matter most; a faithful explanation makes the correct disease drop in rank more than removing k random symptoms.
   - *Plausibility*: how many of the top explained symptoms are listed as frequent features of that disease in HPO/Orphanet annotations.
   - *Stability*: do explanations stay similar when one unimportant symptom is added or removed?
3. **A real-patient benchmark**: train on simulated patients from `phenotype.hpoa`, test on Phenopacket-store and RareBench real cases, and compare with a similarity baseline (Phenomizer-style), LIRICAL (open-source tool), and the published GPT-4 numbers on Phenopacket-store (noting version differences).

The accuracy numbers are unknown until we run the experiments. We will report whatever we get, including where the model is worse.

### Why this is publishable

Explainability is in your title, and the methods we checked report accuracy but not explanation quality. A clear method plus a reusable evaluation on public data, with code released, fits applied bioinformatics venues. Examples to discuss with your professor: BMC Bioinformatics, BMC Medical Informatics and Decision Making, or the IEEE BIBM conference. Pick a target after the first results are in.

Idea B can be added later as an extra model inside Idea A's framework if time allows.

## 5. Datasets and sources

All the data you need is free and public, except MIMIC, which you do not need for the core project. You need three things: the HPO tree, a disease-to-phenotype knowledge file, and real patient cases to test on.

| Resource | What it gives you | Download | Access and license |
| --- | --- | --- | --- |
| [HPO ontology](https://www.obofoundry.org/ontology/hp) | The phenotype tree (terms, IDs, parent-child links). | `https://purl.obolibrary.org/obo/hp.obo` or `hp.json` | Free, no registration. [HPO license](https://human-phenotype-ontology.github.io/license.html): cite the HPO Consortium, show the version/date you used, do not alter the content. |
| [HPO disease annotations (phenotype.hpoa)](https://obophenotype.github.io/human-phenotype-ontology/annotations/phenotype_hpoa) | For each disease (OMIM `MIM:`, Orphanet `ORPHA:` IDs), its HPO terms, plus optional frequency, onset and "NOT" (absent) annotations. This is your main knowledge base. | `https://purl.obolibrary.org/obo/hp/phenotype.hpoa` (also `genes_to_phenotype.txt`) | Same HPO terms. The annotation docs note that reuse of OMIM-derived content may need contact with OMIM; for academic research this is normally fine, but check with your supervisor. |
| [Phenopacket-store](https://monarch-initiative.github.io/phenopacket-store) | Real, published patient case reports converted into GA4GH Phenopacket JSON: each case has HPO terms (present and excluded) and the confirmed disease and gene. This is your main real-patient test set. | [all\_phenopackets.zip](https://github.com/monarch-initiative/phenopacket-store/releases/latest/download/all_phenopackets.zip); helper package [phenopacket-store-toolkit](https://pypi.org/project/phenopacket-store-toolkit/) | Open download, no registration. Cite Danis et al. (see section 2). A related [Zenodo record](https://zenodo.org/records/14907503/latest) holds 4,917 phenopackets from store version 0.1.19, licensed CC BY 4.0. |
| [RareBench](https://huggingface.co/datasets/chenxz/RareBench) | Public patient cases as HPO terms + diagnosis: RAMEDIS (624 cases, 74 diseases), MME (40, 17), HMS (88, 39), LIRICAL (370, 252), PUMCH\_ADM (75, 16). Good as extra external test sets. | `load_dataset('chenxz/RareBench', '<subset>', split='test')` | Apache-2.0, not gated. |
| [Orphadata Science](https://www.orphadata.com/orphadata-science/) | Orphanet's own phenotype annotations for rare diseases, with frequency classes (for example "Very frequent 99-80%"). Useful to cross-check or enrich HPO frequencies. Also [HOOM](https://www.orphadata.com/hoom/) (HPO-ORDO link with frequencies). | From the Orphadata Science page | CC BY 4.0 (per [this Orphanet-authored post](https://network.febs.org/posts/orphadata-data-and-services-to-harness-the-power-of-the-orphanet-knowledge-base)). |
| [Mondo](https://mondo.monarchinitiative.org/pages/download/) | A disease ontology that groups diseases into families and maps between OMIM and Orphanet IDs. Needed if you predict disease groups or merge sources. | `https://purl.obolibrary.org/obo/mondo.json` (also `mondo-rare.owl`) | CC BY 4.0, open. |
| [MIMIC-IV](https://mimic.mit.edu/docs/gettingstarted/) (optional, not recommended) | Real hospital records, mostly ICU, not focused on rare genetic disease and not coded in HPO. | PhysioNet | Needs PhysioNet credentialing, a human-subjects research course, a supervisor reference and a signed data use agreement. Several days of approval. |

**How you will use them (simple plan)**

1. Load `hp.obo` with `pyhpo` to get the tree.
2. Read `phenotype.hpoa` with pandas, keep `aspect = P` rows (phenotypic abnormalities), and build a table disease → list of HPO terms with frequencies.
3. Generate simulated training patients from that table (sample some terms by frequency, replace a few with parent terms, add a few random "noise" terms). This is the standard approach used by Phenomizer and SHEPHERD.
4. Load Phenopacket-store cases as your real test set. Keep only cases whose disease is in your annotation file.
5. Optionally test on RareBench subsets as extra external validation.

MIMIC is not needed: it does not contain rare-disease diagnoses coded in HPO, and getting access takes time with little gain for this title.

## 6. Recommended tech stack

Use plain Python with a few well-known libraries. Everything below is free, runs on a normal laptop (8 GB RAM is enough for the core work), and needs no GPU unless you choose the optional neural model.

| Purpose | Tool | Why this one |
| --- | --- | --- |
| Language | Python 3.11 | Every library here supports it; most bioinformatics code is in Python. |
| Coding environment | VS Code + Jupyter notebooks | Notebooks for exploring, `.py` files for the final pipeline. |
| Environment manager | conda (Miniconda) or `venv` | Keeps project libraries separate from the rest of your system. |
| Version control | Git + GitHub | Backup, history, and a public code link for the paper. |
| Reading HPO | `pyhpo` or `pronto` | Load the HPO tree, find parents/ancestors, compute information content and similarity. |
| Reading patient cases | `phenopackets` (GA4GH Python package) or plain `json` | Phenopacket-store cases are JSON files. |
| Data handling | `pandas`, `numpy` | Tables of patients, terms and diseases. |
| Machine learning | `scikit-learn`, `xgboost` or `lightgbm` | Logistic regression, random forest and gradient boosting baselines. |
| Optional deep model | `PyTorch` (+ `torch_geometric` only if you do the graph idea) | Only if the chosen novelty needs it. |
| Explainability | `shap` | Standard library for per-feature contributions; plus your own term-level explanation code. |
| Charts | `matplotlib`, `seaborn` | Graphs for the report and paper. |
| Demo app (optional) | `Streamlit` | A simple web page where a user picks HPO terms and sees ranked diseases with explanations. |
| Writing | Overleaf (LaTeX) + Zotero | Most conferences need LaTeX; Zotero manages references. |

Avoid for now: large language models as the core model, cloud platforms, databases, and Docker. They add cost and complexity without helping the core research question. LLMs can appear later only as a comparison baseline if the published benchmark results are enough.

## 7. Next phases

Phase 2 starts once you approve a novelty direction (Idea A is recommended). Show this document to your professor first if possible.

1. **Phase 2: Deeper literature check and system design.** Confirm gaps G2 and G3 with a wider search; architecture diagram, modules, data flow.
2. **Phase 3: Environment setup and step-by-step code.** Install Python and libraries, download data, then build module by module: HPO loading, patient simulation, features, model, explanations, demo app. Every module explained in simple English.
3. **Phase 4: Testing and evaluation.** Accuracy metrics (top-1, top-3, top-10, mean reciprocal rank) and explanation metrics, with comparison to baselines.
4. **Phase 5: Documentation.** Project report, research paper draft, graphs, tables and presentation.

### Decision needed from you

- [ ] Choose a direction: Idea A (recommended), B, C, or a mix
- [ ] Tell me your timeline (months left, submission dates) so Phase 2 can be planned to fit
