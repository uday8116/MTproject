"""Phase 7b: improve accuracy (validation papers only, then ONE more look at the test split).

  python scripts/run_phase7b.py --stage val    # steps A-F below, tuned on train papers by paper-grouped CV
  python scripts/run_phase7b.py --stage test   # second use of the test split (refuses to run twice)

Steps (each is measured on validation papers, models trained on train papers only):
  A  Phase 4 model                          (100 candidates, 14 features)  [from Phase 4 files]
  B  wider candidate pool                   (200 candidates, 14 features)
  C  + 3 new symptom-coverage features
  D  + disease prior feature (how many training patients have this disease, own paper left out)
  E  + LightGBM settings chosen by 3-fold paper-grouped cross-validation on train papers
  F  + average of 5 models with different random seeds
The step with the best validation MRR is the final model (rule fixed in advance).
Writes results/phase7b_*.csv and models/final_ensemble/ + models/final_config.json
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rarexai.features import EXTRA_FEATURE_NAMES, FEATURE_NAMES, PairFeaturizer, candidates  # noqa: E402
from rarexai.load import Ontology, load_annotations  # noqa: E402
from rarexai.metrics import bootstrap_ci, paired_bootstrap_diff, summary  # noqa: E402
from rarexai.rerank import EnsembleBooster, LightGBMRanker, ranks_from_scores, tie_aware_ranks  # noqa: E402
from rarexai.retrieve import KnowledgeBase  # noqa: E402

RES, CACHE, MODELS = ROOT / "results", ROOT / "data" / "cache", ROOT / "models"
K = 200
ALL = FEATURE_NAMES + EXTRA_FEATURE_NAMES
NO_PRIOR = [f for f in ALL if f != "log_prior_cases"]
_KB = _FZ = None


def read_cases():
    c = pd.read_csv(RES / "cases_clean.csv")
    c["observed"] = c["observed"].str.split(";")
    c["excluded"] = c["excluded"].fillna("").map(lambda s: [x for x in s.split(";") if x])
    return c.merge(pd.read_csv(RES / "publication_split.csv")[["pmid", "split"]], on="pmid")


def prior_from(cases):
    """disease -> {paper -> number of patients}, from the given (training) cases only."""
    return {d: g.groupby("pmid").size().to_dict() for d, g in cases.groupby("disease_id")}


def _work(chunk):
    out = []
    for row in chunk.itertuples():
        top, scores = candidates(_KB, row.observed, K, row.pmid)
        true_idx = _KB.disease_index[row.disease_id]
        base_rank = float(tie_aware_ranks(scores, np.array([true_idx]))[0])
        closure = set()
        for t in row.observed:
            closure |= _KB.onto.ancestors(t)
        for idx, r in zip(top, tie_aware_ranks(scores, top)):
            d = _KB.diseases[idx]
            out.append((row.case_id, d, int(idx == true_idx), base_rank, *_FZ.features(row.observed, row.excluded, d, row.pmid, r, closure)))
    return pd.DataFrame(out, columns=["case_id", "disease_id", "label", "base_rank", *ALL])


def build(name, cases, prior):
    global _FZ
    path = CACHE / f"pairs7b_{name}_k{K}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    _FZ = PairFeaturizer(_KB, extra=True, prior=prior)
    t0 = time.time()
    with mp.get_context("fork").Pool() as pool:
        df = pd.concat(pool.map(_work, [cases.iloc[i:i + 100] for i in range(0, len(cases), 100)]), ignore_index=True)
    df.to_pickle(path)
    print(f"   built {name}: {len(cases)} cases, {len(df)} pairs, {time.time() - t0:.0f} s", flush=True)
    return df


def load_kb():
    global _KB
    onto = Ontology(ROOT / "data" / "hp.obo")
    _KB = KnowledgeBase(load_annotations(ROOT / "data" / "phenotype.hpoa", onto), onto)


def split_cases():
    cases = read_cases()
    split = pd.read_csv(RES / "publication_split.csv")
    tp = split.loc[split.split == "train", "pmid"].to_numpy()
    es = set(np.random.default_rng(7).choice(tp, size=len(tp) // 10, replace=False))   # same as Phase 4
    tr = cases[cases.split == "train"]
    return (cases[(cases.split == "train") & ~cases.pmid.isin(es)], cases[(cases.split == "train") & cases.pmid.isin(es)],
            cases[cases.split == "val"], cases[cases.split == "test"], tr)


def fit(pairs, feats, params, seed, early=None, n_estimators=None):
    p = {**LightGBMRanker(seed=seed).params, **params}
    if n_estimators:
        p["n_estimators"] = n_estimators
    m = lgb.LGBMRanker(**p)
    keep = lambda d: d[d.groupby("case_id", sort=False)["label"].transform("max") == 1]  # noqa: E731
    tr = keep(pairs)
    kw = {}
    if early is not None:
        es = keep(early)
        kw = dict(eval_set=[(es[feats], es["label"])], eval_group=[es.groupby("case_id", sort=False).size().to_numpy()],
                  eval_at=[1, 5], callbacks=[lgb.early_stopping(50, verbose=False)])
    m.fit(tr[feats], tr["label"], group=tr.groupby("case_id", sort=False).size().to_numpy(), **kw)
    return m.booster_


def rank(pairs, feats, booster):
    return ranks_from_scores(pairs, booster.predict(pairs[feats]))


def row(name, ranks, papers, ref=None):
    s = summary(ranks)
    lo1, hi1 = bootstrap_ci(ranks, papers.loc[ranks.index], "top1")
    lo5, hi5 = bootstrap_ci(ranks, papers.loc[ranks.index], "top5")
    r = {"step": name, "top1": s["top1"], "top1_ci": f"{lo1:.3f}-{hi1:.3f}", "top5": s["top5"], "top5_ci": f"{lo5:.3f}-{hi5:.3f}",
         "top10": s["top10"], "MRR": s["MRR"]}
    if ref is not None:
        for m in ("top1", "MRR"):
            d, lo, hi = paired_bootstrap_diff(ranks, ref, papers.loc[ranks.index], m)
            r[f"{m}_vs_phase4"] = f"{d:+.3f} ({lo:+.3f} to {hi:+.3f})"
    return r


GRID = [dict(num_leaves=l, min_child_samples=m, colsample_bytree=c)
        for l, m, c in [(31, 50, 0.8), (15, 50, 0.8), (63, 50, 0.8), (31, 20, 0.8), (31, 100, 0.8), (31, 50, 0.5)]]


def stage_val():
    load_kb()
    train, early, val, _, train_all = split_cases()
    prior = prior_from(train_all)
    print("1/3 building pairs (200 candidates, new features) ...", flush=True)
    P = {n: build(n, c, prior) for n, c in (("train", train), ("early", early), ("val", val))}
    papers = val.set_index("case_id")["pmid"]
    old = pd.read_csv(RES / "phase4_val_ranks.csv").set_index("case_id")["LightGBM, real train patients"]
    rows = [row("A. Phase 4 model (100 candidates, 14 features)", old, papers)]
    ref = old
    print("2/3 steps B-D ...", flush=True)
    for name, feats in (("B. 200 candidates, same 14 features", FEATURE_NAMES),
                        ("C. + 3 new coverage features", NO_PRIOR),
                        ("D. + disease prior feature", ALL)):
        b = fit(P["train"], feats, {}, 0, P["early"])
        rows.append(row(name, rank(P["val"], feats, b), papers, ref))
        print(name, rows[-1]["top1"], rows[-1]["MRR"], flush=True)

    print("3/3 tuning by 3-fold paper-grouped CV on train papers, then steps E-F ...", flush=True)
    both = pd.concat([P["train"], P["early"]], ignore_index=True)
    case_paper = pd.concat([train, early]).set_index("case_id")["pmid"]
    pm = case_paper.loc[both.case_id.unique()]
    rng = np.random.default_rng(3)
    uniq = pm.unique(); fold_of = dict(zip(uniq, rng.integers(3, size=len(uniq))))
    fold = both.case_id.map(lambda c: fold_of[case_paper[c]])
    cv_rows = []
    for g in GRID:
        mrr = []
        for k in range(3):
            tr, te = both[fold != k], both[fold == k]
            b = fit(tr, ALL, g, 0, n_estimators=400)
            r = rank(te, ALL, b)
            mrr.append((1 / r).mean())
        cv_rows.append({**g, "cv_MRR": float(np.mean(mrr)), "cv_MRR_folds": ";".join(f"{x:.4f}" for x in mrr)})
        print("  ", cv_rows[-1], flush=True)
    cv = pd.DataFrame(cv_rows)
    cv.round(4).to_csv(RES / "phase7b_tuning_cv.csv", index=False)
    best = {k: (int(v) if k != "colsample_bytree" else float(v)) for k, v in cv.sort_values("cv_MRR", ascending=False).iloc[0][list(GRID[0])].items()}
    b = fit(P["train"], ALL, best, 0, P["early"])
    rows.append(row(f"E. + tuned settings {best}", rank(P["val"], ALL, b), papers, ref))
    ens = EnsembleBooster([fit(P["train"], ALL, best, s, P["early"]) for s in range(5)])
    rows.append(row("F. + average of 5 seeds", rank(P["val"], ALL, ens), papers, ref))
    out = pd.DataFrame(rows)
    out.round(4).to_csv(RES / "phase7b_steps_val.csv", index=False)
    print(out.round(3).to_string(index=False), flush=True)

    # final = best validation MRR among B..F (rule fixed in advance); save it
    steps = {"B": (FEATURE_NAMES, None), "D": (ALL, None), "C": (NO_PRIOR, None)}
    best_row = out.iloc[1:].sort_values("MRR", ascending=False).iloc[0]["step"][0]
    print("FINAL STEP (best validation MRR):", best_row, flush=True)
    cfg = {"step": best_row, "k": K, "best_params": best}
    if best_row in "BCD":
        feats = steps[best_row][0]
        models = [fit(P["train"], feats, {}, 0, P["early"])]
    elif best_row == "E":
        feats, models = ALL, [fit(P["train"], ALL, best, 0, P["early"])]
    else:
        feats, models = ALL, ens.boosters
    cfg.update(features=feats, n_models=len(models), extra=feats != FEATURE_NAMES)
    EnsembleBooster(models).save(MODELS / "final_ensemble")
    (MODELS / "final_config.json").write_text(json.dumps(cfg, indent=1))
    # ablation inside the final model: drop prior / drop new features, keep the rest (single seed)
    ab = []
    for name, f in (("final features", feats), ("without disease prior", [x for x in feats if x != "log_prior_cases"]),
                    ("without new coverage features", [x for x in feats if x not in EXTRA_FEATURE_NAMES])):
        bb = fit(P["train"], f, best if best_row in "EF" else {}, 0, P["early"])
        ab.append(row(name + " (single model)", rank(P["val"], f, bb), papers, ref))
    pd.DataFrame(ab).round(4).to_csv(RES / "phase7b_ablation_val.csv", index=False)

    # where the remaining errors are, with the final model
    r = rank(P["val"], feats, EnsembleBooster(models))
    cand = P["val"].groupby("case_id", sort=False)["label"].max()
    cat = pd.Series(np.where(r <= 1, "rank 1", np.where(r <= 5, "top 5, not first",
                    np.where(cand.loc[r.index] == 0, "never among the candidates", "among the candidates, ranked below 5"))), index=r.index)
    cat.value_counts(normalize=True).rename("share").round(4).to_csv(RES / "phase7b_error_summary_val.csv")
    print(cat.value_counts(normalize=True).round(3))
    (RES / "phase7b_val_ranks.csv").write_text(r.rename("rank").to_csv())


def stage_val2():
    """Second validation round: repeat tuning and the 5-model average WITHOUT the disease prior
    (step D showed the prior does not help on validation). Declared before running; still validation only."""
    load_kb()
    train, early, val, _, train_all = split_cases()
    prior = prior_from(train_all)
    P = {n: build(n, c, prior) for n, c in (("train", train), ("early", early), ("val", val))}
    papers = val.set_index("case_id")["pmid"]
    old = pd.read_csv(RES / "phase4_val_ranks.csv").set_index("case_id")["LightGBM, real train patients"]
    prev = pd.read_csv(RES / "phase7b_steps_val.csv")
    both = pd.concat([P["train"], P["early"]], ignore_index=True)
    case_paper = pd.concat([train, early]).set_index("case_id")["pmid"]
    uniq = case_paper.loc[both.case_id.unique()].unique()
    fold_of = dict(zip(uniq, np.random.default_rng(3).integers(3, size=len(uniq))))
    fold = both.case_id.map(lambda c: fold_of[case_paper[c]])
    cv_rows = []
    for g in GRID:
        mrr = []
        for k in range(3):
            b = fit(both[fold != k], NO_PRIOR, g, 0, n_estimators=400)
            mrr.append((1 / rank(both[fold == k], NO_PRIOR, b)).mean())
        cv_rows.append({**g, "cv_MRR": float(np.mean(mrr)), "cv_MRR_folds": ";".join(f"{x:.4f}" for x in mrr)})
        print("  ", cv_rows[-1], flush=True)
    cv = pd.DataFrame(cv_rows)
    cv.round(4).to_csv(RES / "phase7b_tuning_cv_no_prior.csv", index=False)
    best = {k: (int(v) if k != "colsample_bytree" else float(v)) for k, v in cv.sort_values("cv_MRR", ascending=False).iloc[0][list(GRID[0])].items()}
    single = fit(P["train"], NO_PRIOR, best, 0, P["early"])
    boosters = [fit(P["train"], NO_PRIOR, best, s, P["early"]) for s in range(5)]
    cands = {"C. + 3 new coverage features": None,
             f"G. C + tuned settings {best}": [single],
             "H. G + average of 5 seeds": boosters}
    rows = [row(f"{n}", rank(P["val"], NO_PRIOR, EnsembleBooster(b)), papers, old) for n, b in cands.items() if b is not None]
    out = pd.concat([prev, pd.DataFrame(rows)], ignore_index=True)
    out.round(4).to_csv(RES / "phase7b_steps_val.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)
    allsteps = out[~out.step.str.startswith("A")]
    top = allsteps.sort_values("MRR", ascending=False).iloc[0]
    print("FINAL STEP (best validation MRR over B-H):", top["step"], flush=True)
    key = top["step"][0]
    if key in "GH":
        models = [single] if key == "G" else boosters
        EnsembleBooster(models).save(MODELS / "final_ensemble")
        (MODELS / "final_config.json").write_text(json.dumps({"step": key, "k": K, "best_params": best, "features": NO_PRIOR,
                                                              "n_models": len(models), "extra": True}, indent=1))
        r = rank(P["val"], NO_PRIOR, EnsembleBooster(models))
        cand = P["val"].groupby("case_id", sort=False)["label"].max()
        cat = pd.Series(np.where(r <= 1, "rank 1", np.where(r <= 5, "top 5, not first",
                        np.where(cand.loc[r.index] == 0, "never among the candidates", "among the candidates, ranked below 5"))), index=r.index)
        cat.value_counts(normalize=True).rename("share").round(4).to_csv(RES / "phase7b_error_summary_val.csv")
        r.rename("rank").to_csv(RES / "phase7b_val_ranks.csv")
        print(cat.value_counts(normalize=True).round(3))


def stage_test(force):
    out = RES / "phase7b_test_metrics.csv"
    if out.exists() and not force:
        sys.exit("This second look at the test split was already done. Not running again.")
    cfg = json.loads((MODELS / "final_config.json").read_text())
    load_kb()
    train, early, val, test, train_all = split_cases()
    prior = prior_from(train_all)          # training papers only
    pairs = build("test", test, prior)
    papers = test.set_index("case_id")["pmid"]
    ens = EnsembleBooster.load(MODELS / "final_ensemble")
    new = rank(pairs, cfg["features"], ens)
    prev = pd.read_csv(RES / "phase7_test_ranks.csv").set_index("case_id")
    old = prev["Phase 4 LightGBM"]; base = prev["Phase 3 baseline (forward IC)"]
    rows = [row("Phase 3 baseline", base, papers), row("Phase 4 model (first test use, Phase 7)", old, papers),
            row(f"New model, step {cfg['step']} (second test use)", new, papers, old)]
    d = pd.DataFrame(rows)
    for m in ("top5",):
        dd, lo, hi = paired_bootstrap_diff(new, old, papers.loc[new.index], m)
        d.loc[2, "top5_vs_phase4"] = f"{dd:+.3f} ({lo:+.3f} to {hi:+.3f})"
    d.round(4).to_csv(out, index=False)
    new.rename("rank").to_csv(RES / "phase7b_test_ranks.csv")
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["val", "val2", "test"], required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"val": stage_val, "val2": stage_val2}[a.stage]() if a.stage != "test" else stage_test(a.force)
