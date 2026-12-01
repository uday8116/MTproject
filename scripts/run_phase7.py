"""Phase 7: fix model quirks, ablations, error analysis, and the single final test run.

  python scripts/run_phase7.py --stage val     # variants + ablations + error analysis (validation only)
  python scripts/run_phase7.py --stage test    # ONE run on the test split (refuses to run twice)

Stage val (validation papers only, test split untouched):
  1. four model versions: Phase 4 as it was; + ignore frequency-0 annotations; + shrink
     small-sample frequencies; + both. Same candidates, same training patients, same settings.
  2. the version with the best validation MRR is the FINAL model (rule fixed in advance);
     it is saved to models/lgbm_ranker_final.txt.
  3. ablations of the final model: remove one group of features at a time; 3 training seeds.
  4. error analysis of the final model: why does the correct disease not come first?
Stage test: evaluates the Phase 3 baseline, the Phase 4 model and the final model on the test split.

Writes results/phase7_*.csv
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rarexai.features import FEATURE_NAMES, PairFeaturizer, candidates  # noqa: E402
from rarexai.load import Ontology, load_annotations  # noqa: E402
from rarexai.metrics import bootstrap_ci, paired_bootstrap_diff, summary  # noqa: E402
from rarexai.rerank import LightGBMRanker, SymptomMatchRanker, ranks_from_scores, tie_aware_ranks  # noqa: E402
from rarexai.retrieve import KnowledgeBase  # noqa: E402

RES, CACHE = ROOT / "results", ROOT / "data" / "cache"
K = 100
VARIANTS = {  # name -> (fix_zero, shrink)
    "Phase 4 model (as before)": (False, False),
    "+ ignore frequency-0 annotations": (True, False),
    "+ shrink small-sample frequencies": (False, True),
    "+ both fixes": (True, True),
}
GROUPS = {
    "no reverse-match features": ["rev_ic", "sym_ic", "coverage_frequent", "n_missing_very_frequent"],
    "no excluded-symptom features": ["excluded_conflict_n", "excluded_conflict_weight", "n_excluded_terms"],
    "no retrieval rank": ["retrieval_rank_log"],
    "no match-shape features": ["frac_exact", "frac_well_matched", "max_match_ic", "min_match_ic"],
    "forward match only": [f for f in FEATURE_NAMES if f not in ("fwd_ic", "n_patient_terms")],
}
_KB = _FZS = None


def read_cases():
    c = pd.read_csv(RES / "cases_clean.csv")
    c["observed"] = c["observed"].str.split(";")
    c["excluded"] = c["excluded"].fillna("").map(lambda s: [x for x in s.split(";") if x])
    return c.merge(pd.read_csv(RES / "publication_split.csv")[["pmid", "split"]], on="pmid")


def _work(chunk):
    """Candidates and pair features for several featurizers at once (shared retrieval)."""
    out = {v: [] for v in _FZS}
    for row in chunk.itertuples():
        top, scores = candidates(_KB, row.observed, K, row.pmid)
        true_idx = _KB.disease_index[row.disease_id]
        base_rank = float(tie_aware_ranks(scores, np.array([true_idx]))[0])
        cand_ranks = tie_aware_ranks(scores, top)
        closure = set()
        for t in row.observed:
            closure |= _KB.onto.ancestors(t)
        for idx, r in zip(top, cand_ranks):
            d = _KB.diseases[idx]
            for v, fz in _FZS.items():
                out[v].append((row.case_id, d, int(idx == true_idx), base_rank, *fz.features(row.observed, row.excluded, d, row.pmid, r, closure)))
    cols = ["case_id", "disease_id", "label", "base_rank", *FEATURE_NAMES]
    return {v: pd.DataFrame(rows, columns=cols) for v, rows in out.items()}


def pairs_multi(setname, cases, variants):
    """Pairs per variant; reuses the cache. 'Phase 4 model (as before)' reuses the Phase 4 files."""
    paths = {v: CACHE / (f"pairs_{setname}_k{K}.pkl" if variants[v] == (False, False)
                         else f"pairs_{setname}_{int(variants[v][0])}{int(variants[v][1])}_k{K}.pkl") for v in variants}
    todo = [v for v in variants if not paths[v].exists()]
    if todo:
        global _FZS
        _FZS = {v: PairFeaturizer(_KB, *variants[v]) for v in todo}
        t0 = time.time()
        chunks = [cases.iloc[i:i + 100] for i in range(0, len(cases), 100)]
        with mp.get_context("fork").Pool() as pool:
            parts = pool.map(_work, chunks)
        for v in todo:
            pd.concat([p[v] for p in parts], ignore_index=True).to_pickle(paths[v])
        print(f"   built {setname}: {len(cases)} cases, {len(todo)} versions, {time.time() - t0:.0f} s", flush=True)
    return {v: pd.read_pickle(paths[v]) for v in variants}


def metrics_row(name, ranks, papers):
    s = summary(ranks)
    lo1, hi1 = bootstrap_ci(ranks, papers, "top1")
    lo5, hi5 = bootstrap_ci(ranks, papers, "top5")
    return {"model": name, "n": s["n"], "top1": s["top1"], "top1_ci": f"{lo1:.3f}-{hi1:.3f}", "top5": s["top5"],
            "top5_ci": f"{lo5:.3f}-{hi5:.3f}", "top10": s["top10"], "MRR": s["MRR"]}


def load_kb():
    global _KB
    onto = Ontology(ROOT / "data" / "hp.obo")
    _KB = KnowledgeBase(load_annotations(ROOT / "data" / "phenotype.hpoa", onto), onto)
    return _KB


def split_cases():
    cases = read_cases()
    split = pd.read_csv(RES / "publication_split.csv")
    train_papers = split.loc[split.split == "train", "pmid"].to_numpy()
    rng = np.random.default_rng(7)   # same early-stopping papers as Phase 4
    es = set(rng.choice(train_papers, size=len(train_papers) // 10, replace=False))
    return (cases[(cases.split == "train") & ~cases.pmid.isin(es)],
            cases[(cases.split == "train") & cases.pmid.isin(es)], cases[cases.split == "val"], cases[cases.split == "test"])


def stage_val():
    load_kb()
    train, early, val, _ = split_cases()
    print("1/4 building pairs for four versions ...", flush=True)
    P = {s: pairs_multi(s, c, VARIANTS) for s, c in (("train", train), ("early", early), ("val", val))}
    papers = val.set_index("case_id")["pmid"]
    old = pd.read_csv(RES / "phase4_val_ranks.csv").set_index("case_id")

    print("2/4 training and comparing versions ...", flush=True)
    rows, ranks_by = [], {}
    base_booster = lgb.Booster(model_file=str(ROOT / "models" / "lgbm_ranker.txt"))
    for v in VARIANTS:
        if v == "Phase 4 model (as before)":
            r = ranks_from_scores(P["val"][v], base_booster.predict(P["val"][v][FEATURE_NAMES]))
            model = None
        else:
            model = LightGBMRanker(seed=0).fit(P["train"][v], P["early"][v])
            r = ranks_from_scores(P["val"][v], model.score(P["val"][v]))
            model.model.booster_.save_model(str(CACHE / f"variant_{int(VARIANTS[v][0])}{int(VARIANTS[v][1])}.txt"))
        ranks_by[v] = r
        row = metrics_row(v, r, papers.loc[r.index])
        if v != "Phase 4 model (as before)":
            d, lo, hi = paired_bootstrap_diff(r, ranks_by["Phase 4 model (as before)"], papers.loc[r.index], "MRR")
            row["MRR_minus_phase4"], row["diff_ci"] = d, f"{lo:+.3f} to {hi:+.3f}"
        rows.append(row)
    var = pd.DataFrame(rows)
    var.round(4).to_csv(RES / "phase7_variants_val.csv", index=False)
    print(var.round(3).to_string(index=False), flush=True)
    final = var.sort_values("MRR", ascending=False).iloc[0]["model"]   # rule fixed in advance
    print("FINAL VERSION (best validation MRR):", final, flush=True)
    fz, sh = VARIANTS[final]
    (RES / "phase7_final_choice.txt").write_text(f"{final}\nfix_zero={fz}\nshrink={sh}\n")

    print("3/4 ablations and seeds of the final version ...", flush=True)
    final_model = LightGBMRanker(seed=0).fit(P["train"][final], P["early"][final])
    final_model.model.booster_.save_model(str(ROOT / "models" / "lgbm_ranker_final.txt"))
    arows = []
    r = ranks_from_scores(P["val"][final], final_model.score(P["val"][final]))
    arows.append({**metrics_row("final model (all 14 features)", r, papers.loc[r.index]), "kind": "reference"})
    for name, drop in GROUPS.items():
        feats = [f for f in FEATURE_NAMES if f not in drop] if name != "forward match only" else ["fwd_ic", "n_patient_terms"]
        tr, es, va = P["train"][final], P["early"][final], P["val"][final]
        m = lgb.LGBMRanker(**{**LightGBMRanker(seed=0).params})
        m.fit(tr[tr.groupby("case_id", sort=False)["label"].transform("max") == 1][feats],
              tr[tr.groupby("case_id", sort=False)["label"].transform("max") == 1]["label"],
              group=LightGBMRanker._groups(LightGBMRanker._with_positive(tr)),
              eval_set=[(LightGBMRanker._with_positive(es)[feats], LightGBMRanker._with_positive(es)["label"])],
              eval_group=[LightGBMRanker._groups(LightGBMRanker._with_positive(es))], eval_at=[1, 5],
              callbacks=[lgb.early_stopping(50, verbose=False)])
        r = ranks_from_scores(va, m.predict(va[feats]))
        row = metrics_row(name, r, papers.loc[r.index])
        d, lo, hi = paired_bootstrap_diff(r, ranks_from_scores(va, final_model.score(va)), papers.loc[r.index], "MRR")
        row.update(kind="ablation", MRR_minus_final=d, diff_ci=f"{lo:+.3f} to {hi:+.3f}")
        arows.append(row)
    for seed in (1, 2):
        mdl = LightGBMRanker(seed=seed).fit(P["train"][final], P["early"][final])
        r = ranks_from_scores(P["val"][final], mdl.score(P["val"][final]))
        arows.append({**metrics_row(f"final model, training seed {seed}", r, papers.loc[r.index]), "kind": "seed"})
    ab = pd.DataFrame(arows)
    ab.round(4).to_csv(RES / "phase7_ablation_val.csv", index=False)
    print(ab.round(3).to_string(index=False), flush=True)

    print("4/4 error analysis of the final model on validation ...", flush=True)
    va = P["val"][final]
    r = ranks_from_scores(va, final_model.score(va))
    cand = va.groupby("case_id", sort=False).agg(in_top100=("label", "max"), n_cand=("label", "size"))
    feats0 = va[va.label == 1].set_index("case_id")
    cases = val.set_index("case_id")
    kb = _KB
    fz_ = PairFeaturizer(kb, *VARIANTS[final])
    out = []
    for cid, rank in r.items():
        row = cases.loc[cid]
        true_d = row["disease_id"]
        has_profile = bool(fz_.profile(true_d, row["pmid"]))
        n_obs = len(row["observed"])
        if rank <= 1:
            cat = "correct, rank 1"
        elif rank <= 5:
            cat = "correct disease in top 5 (not first)"
        elif not has_profile:
            cat = "disease has no symptoms left once the paper is hidden (cannot be found)"
        elif not cand.loc[cid, "in_top100"]:
            cat = "has symptoms, but not among the first 100 candidates"
        else:
            cat = "among the 100 candidates but ranked below 5"
        out.append({"case_id": cid, "pmid": row["pmid"], "rank": rank, "category": cat, "n_symptoms": n_obs,
                    "n_excluded": len(row["excluded"])})
    err = pd.DataFrame(out)
    err.to_csv(RES / "phase7_error_cases_val.csv", index=False)
    summ = err.groupby("category").agg(patients=("case_id", "size"), median_symptoms=("n_symptoms", "median")).reset_index()
    summ["share"] = summ["patients"] / len(err)
    by_n = err.assign(group=pd.cut(err.n_symptoms, [0, 2, 5, 10, 100], labels=["1-2", "3-5", "6-10", "11+"])) \
              .groupby("group", observed=True).agg(patients=("case_id", "size"), top1=("rank", lambda x: (x <= 1).mean()),
                                                 top5=("rank", lambda x: (x <= 5).mean())).reset_index()
    summ.round(4).to_csv(RES / "phase7_error_summary_val.csv", index=False)
    by_n.round(4).to_csv(RES / "phase7_by_symptom_count_val.csv", index=False)
    print(summ.round(3).to_string(index=False)); print(by_n.round(3).to_string(index=False), flush=True)


def stage_test(force):
    out = RES / "phase7_test_metrics.csv"
    if out.exists() and not force:
        sys.exit("The test split was already used (results/phase7_test_metrics.csv exists). Not running again.")
    choice = (RES / "phase7_final_choice.txt").read_text().splitlines()
    final = choice[0]
    load_kb()
    _, _, _, test = split_cases()
    papers = test.set_index("case_id")["pmid"]
    needed = {"Phase 4 model (as before)": (False, False), final: VARIANTS[final]}
    P = pairs_multi("test", test, needed)
    base_booster = lgb.Booster(model_file=str(ROOT / "models" / "lgbm_ranker.txt"))
    final_booster = lgb.Booster(model_file=str(ROOT / "models" / "lgbm_ranker_final.txt"))
    p0, pf = P["Phase 4 model (as before)"], P[final]
    ranks = {"Phase 3 baseline (forward IC)": p0.groupby("case_id", sort=False)["base_rank"].first(),
             "Symptom matching, two-way (no learning)": ranks_from_scores(p0, SymptomMatchRanker(0.5, 0).score(p0)),
             "Phase 4 LightGBM": ranks_from_scores(p0, base_booster.predict(p0[FEATURE_NAMES])),
             f"Final LightGBM ({final})": ranks_from_scores(pf, final_booster.predict(pf[FEATURE_NAMES]))}
    rows = [metrics_row(n, r, papers.loc[r.index]) for n, r in ranks.items()]
    names = list(ranks)
    for n in names[1:]:
        for ref in (names[0], names[2]):
            if n == ref:
                continue
            for metric in ("top1", "top5", "MRR"):
                d, lo, hi = paired_bootstrap_diff(ranks[n], ranks[ref], papers.loc[ranks[n].index], metric)
                rows.append({"model": f"{n}  minus  {ref}", "n": len(ranks[n]), metric: d, f"{metric}_ci": f"{lo:+.3f} to {hi:+.3f}"})
    pd.DataFrame(rows).round(4).to_csv(out, index=False)
    pd.DataFrame(ranks).assign(pmid=papers.loc[ranks[names[0]].index].values).to_csv(RES / "phase7_test_ranks.csv", index_label="case_id")
    print(pd.DataFrame(rows[:4]).round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["val", "test"], required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    stage_val() if a.stage == "val" else stage_test(a.force)
