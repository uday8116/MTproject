"""Outside check: run the Phase 3 baseline, the Phase 4 model and the final model on RareBench.

Run (after download_rarebench.py, run_phase7b.py):  python scripts/run_rarebench.py
Nothing is tuned here. These patients carry no paper ids, so the patient's own paper CANNOT be hidden
from the disease knowledge: results are not comparable with the strict test (see docs/phase7c-rarebench.md).
Writes results/rarebench_metrics.csv and results/rarebench_ranks.csv
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rarexai.demo_core import load_prior  # noqa: E402
from rarexai.features import FEATURE_NAMES, PairFeaturizer, candidates  # noqa: E402
from rarexai.load import Ontology, load_annotations  # noqa: E402
from rarexai.metrics import bootstrap_mean, summary  # noqa: E402
from rarexai.rerank import EnsembleBooster, tie_aware_ranks  # noqa: E402
from rarexai.retrieve import KnowledgeBase  # noqa: E402

DATA = ROOT / "data" / "rarebench"


def main():
    onto = Ontology(ROOT / "data" / "hp.obo")
    kb = KnowledgeBase(load_annotations(ROOT / "data" / "phenotype.hpoa", onto), onto)
    cfg = json.loads((ROOT / "models" / "final_config.json").read_text())
    fz_new = PairFeaturizer(kb, extra=True, prior=load_prior())
    fz_old = PairFeaturizer(kb)
    new_model = EnsembleBooster.load(ROOT / "models" / "final_ensemble")
    old_model = lgb.Booster(model_file=str(ROOT / "models" / "lgbm_ranker.txt"))
    feat_cols = cfg["features"]
    n_dis = len(kb.diseases)

    ours = pd.read_csv(ROOT / "results" / "cases_clean.csv")
    ours_sets = {(frozenset(o.split(";")), d) for o, d in zip(ours.observed, ours.disease_id)}

    rows = []
    for path in sorted(DATA.glob("*.jsonl")):
        for i, line in enumerate(path.read_text().splitlines()):
            rec = json.loads(line)
            terms = sorted({t for t in (onto.current_id(x) for x in rec["Phenotype"]) if t and onto.is_phenotype(t)})
            gold = [g for g in rec["RareDisease"] if g in kb.disease_index]
            row = {"dataset": path.stem, "case": f"{path.stem}_{i}", "n_terms": len(terms), "gold_in_kb": bool(gold),
                   "duplicate_of_our_case": any((frozenset(terms), g) in ours_sets for g in rec["RareDisease"])}
            if not terms:
                continue
            top, scores = candidates(kb, terms, 200, None)
            gold_idx = np.array([kb.disease_index[g] for g in gold], dtype=int)
            if gold:
                base = float(tie_aware_ranks(scores, gold_idx).min())
            else:
                base = float(n_dis)
            closure = set()
            for t in terms:
                closure |= onto.ancestors(t)
            ranks_ = tie_aware_ranks(scores, top)
            Xn = np.vstack([fz_new.features(terms, [], kb.diseases[d], None, r, closure) for d, r in zip(top, ranks_)])
            Xo = np.vstack([fz_old.features(terms, [], kb.diseases[d], None, r, closure) for d, r in zip(top[:100], ranks_[:100])])
            sn = new_model.predict(Xn[:, :new_model.num_feature()])
            so = old_model.predict(Xo)

            def rank_of(s, pool):
                hit = [j for j, d in enumerate(pool) if d in set(gold_idx)]
                if not hit:
                    return base
                best = max(s[j] for j in hit)
                return 1 + (s > best).sum() + ((s == best).sum() - 1) / 2

            row.update(phase3_baseline=base, phase4_model=rank_of(so, top[:100]), final_model=rank_of(sn, top))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "rarebench_ranks.csv", index=False)

    out = []
    for name, sub in [("all four sets", df)] + [(d, g) for d, g in df.groupby("dataset")]:
        for subset, s2 in (("all cases", sub), ("cases whose disease is in our knowledge", sub[sub.gold_in_kb]),
                           ("... and not a copy of one of our cases", sub[sub.gold_in_kb & ~sub.duplicate_of_our_case])):
            for model in ("phase3_baseline", "phase4_model", "final_model"):
                r = s2[model].to_numpy()
                if len(r) == 0:
                    continue
                sm = summary(r)
                lo, hi = bootstrap_mean((r <= 1).astype(float), np.arange(len(r)))[1:]
                out.append({"data": name, "cases": subset, "n": len(r), "model": model, "top1": sm["top1"], "top1_ci": f"{lo:.3f}-{hi:.3f}",
                            "top5": sm["top5"], "top10": sm["top10"], "MRR": sm["MRR"]})
    res = pd.DataFrame(out)
    res.round(4).to_csv(ROOT / "results" / "rarebench_metrics.csv", index=False)
    from rarexai.metrics import paired_mean_diff
    pr = []
    for name, sub in [("all four sets", df)] + [(d, g) for d, g in df.groupby("dataset")]:
        for a, b in (("final_model", "phase4_model"), ("final_model", "phase3_baseline"), ("phase4_model", "phase3_baseline")):
            for k in (1, 5):
                d, lo, hi = paired_mean_diff((sub[a] <= k).astype(float), (sub[b] <= k).astype(float), np.arange(len(sub)))
                pr.append({"data": name, "n": len(sub), "comparison": f"{a} minus {b}", "metric": f"top{k}",
                           "diff": round(d, 4), "ci": f"{lo:+.3f} to {hi:+.3f}"})
    pd.DataFrame(pr).to_csv(ROOT / "results" / "rarebench_paired.csv", index=False)
    print(pd.DataFrame(pr).to_string(index=False))
    print(df.groupby("dataset").agg(n=("case", "size"), gold_in_kb=("gold_in_kb", "mean"), copies=("duplicate_of_our_case", "sum")))
    print(res[res.cases != "... and not a copy of one of our cases"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
