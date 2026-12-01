"""Phase 7d: why does RAMEDIS work badly, and can we generalise better?

Run (after run_phase7b.py, download_rarebench.py):  python scripts/run_generalization.py
RareBench is OUTSIDE data. To keep a fair final check we split RAMEDIS once (seed 0) into a DEV half
(used to understand the problem and to choose between model variants) and a HELD-OUT half (looked at once,
at the end). The other three RareBench sets act as a guard against making them worse. Our own test split
is NOT used. Selection rule, fixed before running:
    among variants, best RAMEDIS-dev MRR, provided our validation MRR and the guard sets' MRR
    are not more than 0.01 below the Phase 7b model.
Writes results/phase7d_*.csv, models/generalized_ensemble/ and models/generalized_config.json
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase7b as R  # noqa: E402
from rarexai.features import EXTRA_FEATURE_NAMES, FEATURE_NAMES, PairFeaturizer, candidates  # noqa: E402
from rarexai.metrics import bootstrap_mean, paired_mean_diff, summary  # noqa: E402
from rarexai.rerank import EnsembleBooster, ranks_from_scores, tie_aware_ranks  # noqa: E402

RES, CACHE = ROOT / "results", ROOT / "data" / "cache"
ALL, K = R.ALL, R.K
SHIFT = ["excluded_conflict_n", "excluded_conflict_weight", "n_excluded_terms"]   # RareBench has no excluded symptoms
ROBUST = [f for f in R.NO_PRIOR if f not in SHIFT]
SIGN = {"fwd_ic": 1, "rev_ic": 1, "sym_ic": 1, "retrieval_rank_log": -1, "frac_exact": 1, "frac_well_matched": 1,
        "max_match_ic": 1, "min_match_ic": 1, "coverage_frequent": 1, "n_missing_very_frequent": -1,
        "excluded_conflict_n": -1, "excluded_conflict_weight": -1, "weighted_coverage": 1, "covered_fraction": 1}
_FZ = _KB = None


def mono(feats):
    return {"monotone_constraints": [SIGN.get(f, 0) for f in feats], "monotone_constraints_method": "advanced"}


def _work(chunk):
    out = []
    for row in chunk.itertuples():
        top, scores = candidates(_KB, row.observed, K, row.hide)
        gold = np.array([_KB.disease_index[g] for g in row.golds if g in _KB.disease_index], dtype=int)
        base = float(tie_aware_ranks(scores, gold).min()) if len(gold) else float(len(_KB.diseases))
        closure = set()
        for t in row.observed:
            closure |= _KB.onto.ancestors(t)
        for idx, r in zip(top, tie_aware_ranks(scores, top)):
            d = _KB.diseases[idx]
            out.append((row.case_id, d, int(idx in set(gold)), base, *_FZ.features(row.observed, row.excluded, d, row.hide, r, closure)))
    return pd.DataFrame(out, columns=["case_id", "disease_id", "label", "base_rank", *ALL])


def build(name, cases, prior):
    """cases: DataFrame with case_id, observed, excluded, golds (list), hide (paper id or None)."""
    global _FZ
    path = CACHE / f"pairs7d_{name}_k{K}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    _FZ = PairFeaturizer(_KB, extra=True, prior=prior)
    with mp.get_context("fork").Pool() as pool:
        df = pd.concat(pool.map(_work, [cases.iloc[i:i + 100] for i in range(0, len(cases), 100)]), ignore_index=True)
    df.to_pickle(path)
    return df


def rarebench_cases(onto):
    rows = []
    for path in sorted((ROOT / "data" / "rarebench").glob("*.jsonl")):
        for i, line in enumerate(path.read_text().splitlines()):
            rec = json.loads(line)
            terms = sorted({t for t in (onto.current_id(x) for x in rec["Phenotype"]) if t and onto.is_phenotype(t)})
            if terms:
                rows.append({"case_id": f"{path.stem}_{i}", "dataset": path.stem, "observed": terms, "excluded": [],
                             "golds": rec["RareDisease"], "hide": None})
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(0)
    ram = df.index[df.dataset == "RAMEDIS"].to_numpy()
    dev = set(rng.choice(ram, size=len(ram) // 2, replace=False).tolist())
    df["group"] = ["guard" if d != "RAMEDIS" else ("ramedis_dev" if i in dev else "ramedis_heldout") for i, d in zip(df.index, df.dataset)]
    return df


def mrr_top(r):
    s = summary(r.to_numpy())
    return s["top1"], s["top5"], s["MRR"]


def main():
    R.load_kb()
    global _KB
    _KB = R._KB
    onto = _KB.onto
    train, early, val, _, train_all = R.split_cases()
    prior = R.prior_from(train_all)

    print("1/4 building pairs ...", flush=True)
    P = {n: R.build(n, c, prior) for n, c in (("train", train), ("early", early), ("val", val))}   # cached by Phase 7b
    rb = rarebench_cases(onto)
    Prb = build("rarebench", rb, prior)
    group = rb.set_index("case_id")["group"]
    sim = pd.read_pickle(CACHE / "simulated_10000.pkl").assign(golds=lambda d: d.disease_id.map(lambda x: [x]), hide=None)
    Psim = build("sim10000", sim[["case_id", "observed", "excluded", "golds", "hide"]], prior)
    val_ex = val.assign(golds=lambda d: d.disease_id.map(lambda x: [x]), hide=lambda d: d.pmid)
    Pval_noexc = build("val_no_excluded", val_ex.assign(excluded=[[] for _ in range(len(val_ex))])[["case_id", "observed", "excluded", "golds", "hide"]], prior)
    papers = val.set_index("case_id")["pmid"]

    base_model = EnsembleBooster.load(ROOT / "models" / "final_ensemble")
    cfg = json.loads((ROOT / "models" / "final_config.json").read_text())

    def evaluate(booster, feats, label):
        out = {"model": label}
        rv = ranks_from_scores(P["val"], booster.predict(P["val"][feats]))
        out["val_top1"], out["val_top5"], out["val_MRR"] = mrr_top(rv)
        rr = ranks_from_scores(Prb, booster.predict(Prb[feats]))
        for g in ("ramedis_dev", "ramedis_heldout", "guard"):
            sub = rr[group.loc[rr.index] == g]
            out[f"{g}_top1"], out[f"{g}_top5"], out[f"{g}_MRR"] = mrr_top(sub)
        return out, rv, rr

    print("2/4 diagnosis ...", flush=True)
    diag = []
    v0, rv0, rr0 = evaluate(base_model, cfg["features"], "V0 Phase 7b model")
    # (a) did the training data contain real patients with the RAMEDIS diseases?
    seen = set(train_all.disease_id)
    rb_gold = rb.set_index("case_id")["golds"]
    ram_dev = rr0[group.loc[rr0.index] == "ramedis_dev"]
    has_train = rb_gold.loc[ram_dev.index].map(lambda g: any(x in seen for x in g))
    base_rank = Prb.groupby("case_id", sort=False)["base_rank"].first().loc[ram_dev.index]
    for name, m in (("RAMEDIS dev: disease has real training patients", has_train), ("RAMEDIS dev: disease has no real training patients", ~has_train)):
        diag.append({"question": name, "n": int(m.sum()), "phase7b_top1": float((ram_dev[m] <= 1).mean()), "phase7b_top5": float((ram_dev[m] <= 5).mean()), "compared_with": "plain Phase 3 baseline",
                     "baseline_top1": float((base_rank[m] <= 1).mean()), "baseline_top5": float((base_rank[m] <= 5).mean())})
    # (b) what if our validation patients had no excluded symptoms (as in RareBench)?
    r_noexc = ranks_from_scores(Pval_noexc, base_model.predict(Pval_noexc[cfg["features"]]))
    diag.append({"question": "our validation patients with their excluded symptoms removed", "n": len(r_noexc), "phase7b_top1": float((r_noexc <= 1).mean()),
                 "phase7b_top5": float((r_noexc <= 5).mean()), "compared_with": "same model, excluded symptoms present (normal validation)",
                 "baseline_top1": float((rv0 <= 1).mean()), "baseline_top5": float((rv0 <= 5).mean())})
    # (c) size of the problem: patients' number of terms and disease profile size
    pd.DataFrame(diag).round(4).to_csv(RES / "phase7d_diagnosis.csv", index=False)
    print(pd.DataFrame(diag).round(3).to_string(index=False), flush=True)

    print("3/4 variants ...", flush=True)
    both = pd.concat([P["train"], P["early"]], ignore_index=True)
    sim_all = Psim
    variants = {
        "V1 drop excluded-symptom features": (ROBUST, {}, False),
        "V2 monotone constraints": (R.NO_PRIOR, mono(R.NO_PRIOR), False),
        "V3 V1 + monotone": (ROBUST, mono(ROBUST), False),
        "V4 V3 + simulated patients": (ROBUST, mono(ROBUST), True),
        "V5 V1 + simulated patients": (ROBUST, {}, True),
    }
    results = [v0]
    models = {}
    for name, (feats, params, use_sim) in variants.items():
        tr = pd.concat([P["train"], sim_all], ignore_index=True) if use_sim else P["train"]
        boosters = [R.fit(tr, feats, {**R.GRID[0], **params}, s, P["early"]) for s in range(3)]
        ens = EnsembleBooster(boosters)
        o, _, _ = evaluate(ens, feats, name)
        results.append(o)
        models[name] = (ens, feats)
        print(pd.DataFrame([o]).round(3).to_string(index=False, header=False), flush=True)
    res = pd.DataFrame(results)
    res.round(4).to_csv(RES / "phase7d_variants.csv", index=False)

    print("4/4 selection and one look at the held-out half ...", flush=True)
    ok = res[(res.model != v0["model"]) & (res.val_MRR >= v0["val_MRR"] - 0.01) & (res.guard_MRR >= v0["guard_MRR"] - 0.01)]
    if ok.empty:
        print("NO VARIANT PASSES THE RULE; keeping the Phase 7b model")
        (RES / "phase7d_selection.txt").write_text("no variant passed; Phase 7b model kept\n")
        return
    chosen = ok.sort_values("ramedis_dev_MRR", ascending=False).iloc[0]["model"]
    ens, feats = models[chosen]
    ens.save(ROOT / "models" / "generalized_ensemble")
    (ROOT / "models" / "generalized_config.json").write_text(json.dumps({"variant": chosen, "features": feats, "k": K, "extra": True}, indent=1))
    (RES / "phase7d_selection.txt").write_text(chosen + "\n")
    print("CHOSEN:", chosen, flush=True)
    # final comparison on every RareBench group and our validation, with paired intervals over cases
    rn = ranks_from_scores(Prb, ens.predict(Prb[feats]))
    rows = []
    base_all = Prb.groupby("case_id", sort=False)["base_rank"].first()
    for g in ("ramedis_dev", "ramedis_heldout", "guard"):
        idx = rr0.index[group.loc[rr0.index] == g]
        for k in (1, 5):
            for a, b, an, bn in ((rn, rr0, "chosen", "phase7b"), (rn, base_all, "chosen", "baseline"), (rr0, base_all, "phase7b", "baseline")):
                d, lo, hi = paired_mean_diff((a.loc[idx] <= k).astype(float), (b.loc[idx] <= k).astype(float), np.arange(len(idx)))
                rows.append({"group": g, "n": len(idx), "metric": f"top{k}", "comparison": f"{an} minus {bn}", "diff": round(d, 4), "ci": f"{lo:+.3f} to {hi:+.3f}",
                             f"{an}_value": round(float((a.loc[idx] <= k).mean()), 4), f"{bn}_value": round(float((b.loc[idx] <= k).mean()), 4)})
    pd.DataFrame(rows).to_csv(RES / "phase7d_chosen_vs_others.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    rv = ranks_from_scores(P["val"], ens.predict(P["val"][feats]))
    d, lo, hi = R.paired_bootstrap_diff(rv, rv0, papers.loc[rv.index], "MRR")
    print(f"our validation: chosen top1 {(rv <= 1).mean():.3f} MRR {(1 / rv).mean():.3f}; MRR change vs Phase 7b {d:+.3f} ({lo:+.3f} to {hi:+.3f})")


if __name__ == "__main__":
    main()
