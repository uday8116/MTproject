"""Phase 6: how good are the explanations?  (VALIDATION papers only)

Run (after prepare_data.py, run_phase4.py):  python scripts/run_phase6.py [--limit N]
Takes about 15-30 minutes on 4 cores. The test split is not touched.

Plan (written before looking at results; see docs/phase6-explanation-evaluation.md):
  patients : validation patients with 4 to 20 symptoms (target = the model's top-1 disease)
  Q1 faithfulness : remove the k=1,2,3 symptoms a method ranks highest -> score drop (bigger is
        better); keep only those k -> score gain (bigger is better); vs 20 random orders
  Q2 opposing     : does removing the symptom Shapley calls most "pulling down" raise the score?
  Q3 plausibility : share of the top-k symptoms that the disease can actually explain
  Q4 stability    : (a) a different random seed, (b) dropping one random symptom
  Q5 missing      : do suggested missing symptoms hit symptoms the doctor ruled out?
  Q6 sanity       : explanations of a model trained on shuffled labels should look different
  Q7 TreeSHAP     : which of the 14 model features move the score (feature level, not comparable)
Writes results/phase6_*.csv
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

from rarexai.explain import Explainer  # noqa: E402
from rarexai.features import FEATURE_NAMES, PairFeaturizer  # noqa: E402
from rarexai.load import Ontology, load_annotations  # noqa: E402
from rarexai.metrics import bootstrap_mean, paired_mean_diff  # noqa: E402
from rarexai.rerank import LightGBMRanker  # noqa: E402
from rarexai.retrieve import KnowledgeBase  # noqa: E402
from rarexai.xeval import (KS, METHODS, attributions, evaluate_patient, feature_row,  # noqa: E402
                           missing_symptom_test)

RES = ROOT / "results"
MIN_SYMPTOMS, MAX_SYMPTOMS = 4, 20
_EX = None


def parse(row):
    obs = row["observed"].split(";")
    exc = [x for x in str(row["excluded"]).split(";") if x and x != "nan"]
    return obs, exc


def work(args):
    i, case_id, obs, exc, pmid, true_d = args
    t0 = time.time()
    out = {"case_id": case_id, "pmid": pmid, "true_disease": true_d}
    out.update(evaluate_patient(_EX, obs, exc, pmid, true_d, seed=i))
    miss = missing_symptom_test(_EX, obs, exc, pmid, true_d, seed=i)
    if miss:
        out.update({f"miss_{k}": v for k, v in miss.items()})
    out["seconds"] = time.time() - t0
    return out


def table(df, cols, label):
    rows = []
    for c in cols:
        mean, lo, hi = bootstrap_mean(df[c], df["pmid"])
        rows.append({"measure": label(c), "n_patients": int(df[c].notna().sum()), "mean": mean, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def main():
    global _EX
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N patients (smoke test)")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--final", action="store_true", help="explain the Phase 7b model; files get the suffix _final")
    a = ap.parse_args()

    onto = Ontology(ROOT / "data" / "hp.obo")
    kb = KnowledgeBase(load_annotations(ROOT / "data" / "phenotype.hpoa", onto), onto)
    if a.final:
        from rarexai.demo_core import load_explainer
        _EX = load_explainer()[0]
    else:
        _EX = Explainer(kb, PairFeaturizer(kb), lgb.Booster(model_file=str(ROOT / "models" / "lgbm_ranker.txt")))
    SUF = "_final" if a.final else ""
    cases = pd.read_csv(RES / "cases_clean.csv").set_index("case_id")
    val = pd.read_csv(RES / "phase4_val_ranks.csv")[["case_id", "LightGBM, real train patients"]]
    split = pd.read_csv(RES / "publication_split.csv")
    assert set(split.loc[split["split"] == "val", "pmid"]) >= set(cases.loc[val.case_id, "pmid"])  # validation only
    n_sym = val.case_id.map(lambda c: len(cases.loc[c, "observed"].split(";")))
    keep = val[(n_sym >= MIN_SYMPTOMS) & (n_sym <= MAX_SYMPTOMS)]
    print(f"validation patients {len(val)}; with {MIN_SYMPTOMS}-{MAX_SYMPTOMS} symptoms {len(keep)}")
    if a.limit:
        keep = keep.iloc[:a.limit]
    jobs = []
    for i, c in enumerate(keep.case_id):
        r = cases.loc[c]
        obs, exc = parse(r)
        jobs.append((i, c, obs, exc, r["pmid"], r["disease_id"]))

    t0 = time.time()
    with mp.get_context("fork").Pool(a.procs) as pool:
        out = []
        for k, res in enumerate(pool.imap_unordered(work, jobs, chunksize=4), 1):
            out.append(res)
            if k % 50 == 0:
                print(f"  {k}/{len(jobs)} patients, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(out).sort_values("case_id").reset_index(drop=True)
    df = df.merge(val.rename(columns={"LightGBM, real train patients": "phase4_rank"}), on="case_id")
    df.to_csv(RES / f"phase6_per_patient{SUF}.csv", index=False)
    print(f"done in {time.time() - t0:.0f} s; slowest patient {df.seconds.max():.0f} s")

    # ---- Q1 faithfulness and Q3 plausibility
    names = METHODS + ["random"]
    faith = []
    for kind, lab in (("del", "score drop when top-k removed"), ("ins", "score gain when only top-k kept"),
                      ("plaus", "share of top-k the disease can explain")):
        for k in KS:
            for m in names:
                mean, lo, hi = bootstrap_mean(df[f"{m}__{kind}{k}"], df["pmid"])
                _, dlo, dhi = paired_mean_diff(df[f"{m}__{kind}{k}"], df[f"random__{kind}{k}"], df["pmid"])
                d, dlo, dhi = paired_mean_diff(df[f"{m}__{kind}{k}"], df[f"random__{kind}{k}"], df["pmid"])
                faith.append({"measure": lab, "k": k, "method": m, "mean": mean, "ci_low": lo, "ci_high": hi,
                              "minus_random": d, "minus_random_low": dlo, "minus_random_high": dhi})
    faith = pd.DataFrame(faith)
    faith.to_csv(RES / f"phase6_faithfulness{SUF}.csv", index=False)

    # shapley versus each other method, paired
    pair = []
    for kind in ("del", "ins"):
        for k in KS:
            for m in [x for x in names if x != "shapley"]:
                d, lo, hi = paired_mean_diff(df[f"shapley__{kind}{k}"], df[f"{m}__{kind}{k}"], df["pmid"])
                pair.append({"measure": kind, "k": k, "shapley_minus": m, "diff": d, "ci_low": lo, "ci_high": hi})
    pd.DataFrame(pair).to_csv(RES / f"phase6_shapley_vs_others{SUF}.csv", index=False)

    # ---- Q2 opposing
    opp = df[df.opp_applicable == 1]
    q2 = table(opp, ["opp_shapley_rise", "opp_random_rise"], lambda c: c)
    q2.insert(1, "note", ["share of patients where removing Shapley's most-opposing symptom RAISES the score",
                          "same, for a randomly chosen symptom"])
    q2.to_csv(RES / f"phase6_opposing{SUF}.csv", index=False)

    # ---- Q4 stability
    stab = []
    samp = df[df.method_exact == 0]
    for c, lab in (("seed_spearman", "sampled patients: rank correlation, seed 0 vs seed 1"),
                   ("seed_same_top", "sampled patients: same strongest symptom, seed 0 vs seed 1")):
        mean, lo, hi = bootstrap_mean(samp[c], samp["pmid"])
        stab.append({"measure": lab, "method": "shapley", "n_patients": int(samp[c].notna().sum()), "mean": mean, "ci_low": lo, "ci_high": hi})
    for m in METHODS:
        for c, lab in ((f"{m}__pert_spearman", "drop one random symptom: rank correlation of the rest"),
                       (f"{m}__pert_same_top", "drop one random symptom: same strongest symptom")):
            mean, lo, hi = bootstrap_mean(df[c], df["pmid"])
            stab.append({"measure": lab, "method": m, "n_patients": int(df[c].notna().sum()), "mean": mean, "ci_low": lo, "ci_high": hi})
    pd.DataFrame(stab).to_csv(RES / f"phase6_stability{SUF}.csv", index=False)

    # ---- Q5 missing symptoms
    mc = df[df.miss_pool.notna()] if "miss_pool" in df else df.iloc[0:0]
    if len(mc):
        rows = []
        for kind in ("p5", "hit5"):
            for m in ("gain", "frequency", "random"):
                mean, lo, hi = bootstrap_mean(mc[f"miss_{kind}_{m}"], mc["pmid"])
                rows.append({"measure": {"p5": "precision@5", "hit5": "at least one hit in top 5"}[kind],
                             "ranking": {"gain": "model score gain", "frequency": "plain frequency", "random": "random"}[m],
                             "n_patients": len(mc), "mean": mean, "ci_low": lo, "ci_high": hi})
            for m in ("frequency", "random"):
                d, lo, hi = paired_mean_diff(mc[f"miss_{kind}_gain"], mc[f"miss_{kind}_{m}"], mc["pmid"])
                rows.append({"measure": {"p5": "precision@5", "hit5": "at least one hit in top 5"}[kind],
                             "ranking": f"score gain minus {m}", "n_patients": len(mc), "mean": d, "ci_low": lo, "ci_high": hi})
        pd.DataFrame(rows).to_csv(RES / f"phase6_missing{SUF}.csv", index=False)

    # ---- Q6 sanity: shuffled-label model, and Q7 TreeSHAP, on a fixed subset of small patients
    sub = df[(df.n_symptoms <= 8)].head(150)
    pairs = pd.read_pickle(ROOT / "data" / "cache" / "pairs_train_k100.pkl")
    rng = np.random.default_rng(0)
    pairs = pairs.copy()
    pairs["label"] = pairs.groupby("case_id", sort=False)["label"].transform(lambda s: rng.permutation(s.to_numpy()))
    shuffled = LightGBMRanker(seed=0, n_estimators=200).fit(pairs)
    ex2 = Explainer(kb, _EX.fz, shuffled.model.booster_)
    import shap
    tree = None if a.final else shap.TreeExplainer(_EX.booster)   # TreeSHAP needs a single tree model
    sanity, feats = [], []
    for _, r in sub.iterrows():
        obs, exc = parse(cases.loc[r.case_id])
        obs = sorted(set(obs)); exc = [e for e in exc if e not in obs]
        d_idx = kb.disease_index[r.top_disease]
        profile = _EX.fz.profile(r.top_disease, r.pmid)
        g1, g2 = _EX.game(obs, exc, [d_idx], r.pmid), ex2.game(obs, exc, [d_idx], r.pmid)
        p1 = g1.shapley()[0][:, 0]; p2 = g2.shapley()[0][:, 0]
        from rarexai.xeval import _safe_spearman
        sanity.append({"case_id": r.case_id, "spearman_real_vs_shuffled": _safe_spearman(p1, p2),
                       "same_top": int(np.argmax(p1) == np.argmax(p2)),
                       "chance_same_top": 1 / len(obs)})
        if tree is not None:
            x = feature_row(_EX, obs, exc, d_idx, r.pmid)
            sv = tree.shap_values(x.reshape(1, -1))[0]
            feats.append({"case_id": r.case_id, **{f: float(s) for f, s in zip(FEATURE_NAMES, sv)}})
    s = pd.DataFrame(sanity)
    s.to_csv(RES / f"phase6_sanity_shuffled_model{SUF}.csv", index=False)
    if not feats:
        print(s[["spearman_real_vs_shuffled", "same_top", "chance_same_top"]].mean())
        return
    f = pd.DataFrame(feats)
    imp = (f.drop(columns="case_id").abs().mean().sort_values(ascending=False)
           .rename("mean_abs_treeshap").reset_index().rename(columns={"index": "feature"}))
    imp["share_of_patients_where_it_is_the_largest"] = [
        float((f.drop(columns="case_id").abs().idxmax(axis=1) == n).mean()) for n in imp["feature"]]
    imp.to_csv(RES / f"phase6_treeshap_features{SUF}.csv", index=False)
    print(s[["spearman_real_vs_shuffled", "same_top", "chance_same_top"]].mean())
    print(faith[faith.k == 1].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
