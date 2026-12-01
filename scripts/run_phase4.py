"""Phase 4: build features, train the rankers, evaluate on the validation split.

Run (after scripts/prepare_data.py):  python scripts/run_phase4.py
Takes about 10-20 minutes on a laptop (feature building is the slow part;
it uses all CPU cores and caches its work in data/cache/).

Everything is evaluated with leave-one-paper-out (LOPO) on VALIDATION papers.
The test papers are not touched in this phase.

Writes to results/:
  phase4_val_metrics.csv       top-1/5/10, MRR with 95% intervals, per model
  phase4_val_vs_baseline.csv   paired difference of each model vs the Phase 3 baseline
  phase4_val_ranks.csv         rank of the correct disease per validation patient, per model
  phase4_tuning_grid.csv       weights tried for the symptom-matching ranker (train split)
  phase4_feature_importance.csv  what the LightGBM model relies on
  phase4_seed_stability.csv    LightGBM results for 3 random seeds
and saves the trained LightGBM model to models/lgbm_ranker.txt
"""
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rarexai.features import PairFeaturizer  # noqa: E402
from rarexai.load import Ontology, load_annotations  # noqa: E402
from rarexai.metrics import bootstrap_ci, paired_bootstrap_diff, summary  # noqa: E402
from rarexai.rerank import LightGBMRanker, SymptomMatchRanker, build_pairs, ranks_from_scores  # noqa: E402
from rarexai.retrieve import KnowledgeBase  # noqa: E402
from rarexai.simulate import simulate_patients  # noqa: E402
from rarexai.split import annotations_without  # noqa: E402

DATA, RESULTS, CACHE = ROOT / "data", ROOT / "results", ROOT / "data" / "cache"
K = 100          # candidates re-ranked per patient
N_SIMULATED = 10_000
_KB = _FZ = None  # shared with worker processes


def read_cases() -> pd.DataFrame:
    c = pd.read_csv(RESULTS / "cases_clean.csv")
    c["observed"] = c["observed"].str.split(";")
    c["excluded"] = c["excluded"].fillna("").map(lambda s: [x for x in s.split(";") if x])
    return c


def _work(args):
    chunk, lopo = args
    return build_pairs(chunk, _KB, _FZ, K, lopo)


def pairs_for(name: str, cases: pd.DataFrame, lopo: bool) -> pd.DataFrame:
    """Build (or load from cache) the candidate pairs for a set of cases."""
    path = CACHE / f"pairs_{name}_k{K}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    t0 = time.time()
    chunks = [(cases.iloc[i:i + 200], lopo) for i in range(0, len(cases), 200)]
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else None
    if ctx:
        with ctx.Pool() as pool:
            parts = pool.map(_work, chunks)
    else:  # Windows: no fork, run in one process
        parts = [_work(c) for c in chunks]
    pairs = pd.concat(parts, ignore_index=True)
    pairs.to_pickle(path)
    print(f"   {name}: {len(cases)} cases -> {len(pairs)} pairs in {time.time() - t0:.0f} s")
    return pairs


def main() -> None:
    global _KB, _FZ
    CACHE.mkdir(parents=True, exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)

    print("1/6 Loading data ...")
    onto = Ontology(DATA / "hp.obo")
    ann = load_annotations(DATA / "phenotype.hpoa", onto)
    _KB = KnowledgeBase(ann, onto)
    _FZ = PairFeaturizer(_KB)
    cases = read_cases()
    split = pd.read_csv(RESULTS / "publication_split.csv")
    cases = cases.merge(split[["pmid", "split"]], on="pmid")

    # hold back 10% of TRAIN papers for LightGBM early stopping
    train_papers = split.loc[split.split == "train", "pmid"].to_numpy()
    rng = np.random.default_rng(7)
    es_papers = set(rng.choice(train_papers, size=len(train_papers) // 10, replace=False))
    train = cases[(cases.split == "train") & ~cases.pmid.isin(es_papers)]
    early = cases[(cases.split == "train") & cases.pmid.isin(es_papers)]
    val = cases[cases.split == "val"]
    print(f"   train {len(train)} / early-stop {len(early)} / validation {len(val)} patients")

    print("2/6 Building candidate features (leave-one-paper-out) ...")
    p_train = pairs_for("train", train, lopo=True)
    p_early = pairs_for("early", early, lopo=True)
    p_val = pairs_for("val", val, lopo=True)

    print("3/6 Simulating patients from train-paper annotations only ...")
    held_out = split.loc[split.split != "train", "pmid"]
    sim_ann = annotations_without(ann, held_out)
    sim_path = CACHE / f"simulated_{N_SIMULATED}.pkl"
    if sim_path.exists():
        sim = pd.read_pickle(sim_path)
    else:
        sim = simulate_patients(sim_ann, onto, _KB.diseases, N_SIMULATED, seed=0)
        sim.to_pickle(sim_path)
    p_sim = pairs_for(f"sim{N_SIMULATED}", sim, lopo=False)

    print("4/6 Tuning the symptom-matching ranker on train patients ...")
    smr, grid = SymptomMatchRanker.tune(p_train)
    grid.round(4).to_csv(RESULTS / "phase4_tuning_grid.csv", index=False)
    print(f"   chosen weights: a = {smr.a} (forward), b = {smr.b} (excluded conflicts)")

    print("5/6 Training LightGBM rankers ...")
    models = {
        "LightGBM, real train patients": LightGBMRanker(seed=0).fit(p_train, p_early),
        "LightGBM, simulated patients": LightGBMRanker(seed=0).fit(p_sim, p_early),
        "LightGBM, real + simulated": LightGBMRanker(seed=0).fit(pd.concat([p_train, p_sim]), p_early),
    }
    best_name = max(models, key=lambda m: (1 / ranks_from_scores(p_early, models[m].score(p_early))).mean())
    print(f"   best on early-stop papers: {best_name}")
    models[best_name].model.booster_.save_model(str(ROOT / "models" / "lgbm_ranker.txt"))
    models[best_name].importance().round(4).to_csv(RESULTS / "phase4_feature_importance.csv", index=False)

    print("6/6 Evaluating on validation papers ...")
    base = p_val.groupby("case_id", sort=False)["base_rank"].first()
    ranks = {"Phase 3 baseline (forward IC)": base,
             "Symptom matching, two-way (no learning)": ranks_from_scores(p_val, SymptomMatchRanker(0.5, 0).score(p_val)),
             f"Symptom matching, tuned (a={smr.a}, b={smr.b})": ranks_from_scores(p_val, smr.score(p_val))}
    for name, m in models.items():
        ranks[name] = ranks_from_scores(p_val, m.score(p_val))
    ranks = pd.DataFrame(ranks)
    papers = val.set_index("case_id").loc[ranks.index, "pmid"]
    ranks.assign(pmid=papers.values).to_csv(RESULTS / "phase4_val_ranks.csv", index_label="case_id")

    rows, diffs = [], []
    for name in ranks:
        s = summary(ranks[name])
        lo1, hi1 = bootstrap_ci(ranks[name], papers, "top1")
        lo5, hi5 = bootstrap_ci(ranks[name], papers, "top5")
        rows.append({"model": name, **s, "top1_ci": f"{lo1:.3f}-{hi1:.3f}", "top5_ci": f"{lo5:.3f}-{hi5:.3f}"})
        if name != "Phase 3 baseline (forward IC)":
            for metric in ("top1", "top5"):
                d, lo, hi = paired_bootstrap_diff(ranks[name], ranks["Phase 3 baseline (forward IC)"], papers, metric)
                diffs.append({"model": name, "metric": metric, "difference": d, "ci_low": lo, "ci_high": hi})
    table = pd.DataFrame(rows).round(4)
    table.to_csv(RESULTS / "phase4_val_metrics.csv", index=False)
    pd.DataFrame(diffs).round(4).to_csv(RESULTS / "phase4_val_vs_baseline.csv", index=False)
    print(table.to_string(index=False))
    print(pd.DataFrame(diffs).round(4).to_string(index=False))

    # stability: same best setup, three seeds
    train_sets = {"LightGBM, real train patients": p_train, "LightGBM, simulated patients": p_sim,
                  "LightGBM, real + simulated": pd.concat([p_train, p_sim])}
    stab = []
    for seed in (0, 1, 2):
        m = LightGBMRanker(seed=seed).fit(train_sets[best_name], p_early)
        stab.append({"seed": seed, **summary(ranks_from_scores(p_val, m.score(p_val)))})
    stab = pd.DataFrame(stab).round(4)
    stab.to_csv(RESULTS / "phase4_seed_stability.csv", index=False)
    print(stab.to_string(index=False))
    in_k = p_val.groupby("case_id")["label"].max().mean()
    print(f"Correct disease among the top {K} candidates for {in_k:.1%} of validation patients")


if __name__ == "__main__":
    main()
