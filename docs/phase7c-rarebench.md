# Phase 7c: Outside check on RareBench

Dec 1, 2026 · @maheswarareddy

## Result in one paragraph

We ran the Phase 3 baseline, the Phase 4 model and the new Phase 7b model on 1,122 patients from RareBench, a public benchmark we never used for training or tuning. **The learned models beat the baseline for top-1 (+4 to +5 points overall), but not clearly for top-5, and the new Phase 7b model is not better than the Phase 4 model here: top-1 is the same and top-5 is lower (-2.5 points, interval -3.7 to -1.4).** So the gain we saw on our own test split (+4.7 top-1) did **not** carry over to this outside data. The numbers also cannot be compared with our strict test, because these patients carry no paper ids, so we could not hide their source papers.

## What was run

* Data: `data.zip` from the RareBench dataset on huggingface.co (Apache-2.0): **HMS** (88 patients), **LIRICAL** (370), **MME** (40), **RAMEDIS** (624). The fifth set, PUMCH_ADM, is not in the public file. Download: `python scripts/download_rarebench.py`.
* Each patient: a list of HPO terms and one or more correct disease ids (OMIM or ORPHA). A hit is counted when the **best** of the correct ids is ranked. Terms were mapped to current HPO ids. 1,121 of 1,122 patients have a correct disease that exists in our knowledge base (the other one counts as a miss).
* Nothing was tuned. The models are the saved Phase 4 and Phase 7b models. Excluded symptoms are not available, so those features are empty.
* **No hiding of source papers.** Our strict test removes the patient's own paper from the disease knowledge. RareBench has no paper ids, so this was not possible. LIRICAL, MME and HMS cases come from published reports, so the disease knowledge may already contain them, which makes those numbers **too optimistic**. We found exactly 8 LIRICAL patients that are identical to cases in our own data (same symptoms and disease). RAMEDIS comes from a metabolic-disease database and is less likely to be affected.
* Confidence intervals resample patients, not papers, so they are somewhat too narrow.

## Results

All patients pooled (1,122) and per set. Top-1 / top-5 / top-10 / MRR.

| Set (patients) | Phase 3 baseline | Phase 4 model | Phase 7b model |
| --- | --- | --- | --- |
| All pooled (1,122) | 23.7 / 47.3 / 59.0 / 0.357 | 28.4 / 47.6 / 55.4 / 0.381 | 27.8 / 45.1 / 53.9 / 0.372 |
| RAMEDIS (624) | 12.3 / 37.0 / 53.8 / 0.249 | 14.1 / 35.1 / 44.7 / 0.248 | 12.3 / 31.4 / 41.8 / 0.228 |
| LIRICAL (370, partly leaked) | 44.1 / 67.0 / 71.1 / 0.555 | 52.4 / 69.5 / 73.8 / 0.607 | 54.3 / 69.2 / 74.1 / 0.620 |
| MME (40) | 40.0 / 72.5 / 82.5 / 0.553 | 60.0 / 82.5 / 87.5 / 0.692 | 65.0 / 85.0 / 87.5 / 0.732 |
| HMS (88) | 11.4 / 26.1 / 34.1 / 0.196 | 14.8 / 28.4 / 39.8 / 0.231 | 9.1 / 22.7 / 39.8 / 0.187 |

Paired differences (pooled, 95% interval), `results/rarebench_paired.csv`:

* Phase 7b minus Phase 4: top-1 -0.6 points (-2.1 to +0.7); top-5 **-2.5** (-3.7 to -1.4).
* Phase 7b minus baseline: top-1 **+4.1** (+2.0 to +6.1); top-5 -2.2 (-5.0 to +0.3).
* Phase 4 minus baseline: top-1 **+4.7** (+2.7 to +6.9); top-5 +0.3 (-2.3 to +2.7).

## What this means

* **The learned re-ranker helps the first guess**, also on outside data (top-1 +4 to +5 points), and clearly on the small MME set (+20 to +25). This supports the main claim a little.
* **The Phase 7b improvement is not confirmed.** On RAMEDIS (more than half the patients) the new model is worse than Phase 4 and no better than the baseline for top-1, and worse for top-5. A plausible reason (not tested): the new coverage features reward diseases whose symptom list the patient covers well, and RAMEDIS patients are metabolic cases with many shared symptoms across diseases. We should not claim the Phase 7b gain holds outside our own data.
* The baseline is hard to beat for top-5 and top-10 on RAMEDIS. The strict test on our own data (where the baseline is much weaker because of hidden papers) flatters learned models more than this setting does.
* Because the Phase 4 model and the Phase 7b model each win on different sets, for the thesis we should report **both** models, not only the newest.

## Limits

* No source-paper hiding (see above): absolute numbers are not comparable with our test split; LIRICAL, MME and HMS may be optimistic.
* PUMCH_ADM missing; four sets only.
* Cases from one paper are not independent, so intervals are too narrow.
* We did not explain these patients or run the Phase 6 checks on them.

## What was built

| File | What it does |
| --- | --- |
| `scripts/download_rarebench.py` | Downloads the four public RareBench sets to `data/rarebench/` (not committed). |
| `scripts/run_rarebench.py` | Runs the three models, writes `results/rarebench_metrics.csv`, `rarebench_paired.csv`, `rarebench_ranks.csv`. |
