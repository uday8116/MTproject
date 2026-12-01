"""Phase 5: worked examples and sanity checks for the explainer.

Run (after prepare_data.py and run_phase4.py):  python scripts/run_phase5.py
Takes about 10 minutes on a laptop.

Worked examples are chosen by a FIXED RULE, not by hand. From the validation
patients, in the order of results/phase4_val_ranks.csv (the LightGBM model
trained on real patients), take the first patient who is:
  A. ranked 1st (correct disease first)
  B. ranked 2nd to 5th
  C. ranked worse than 5th (the model failed)
  D. has 10 or more symptoms, the correct disease in the top 5, and is not patient A
     (uses the sampled Shapley path)

Sanity checks (100 random validation patients, seed 0):
  1. the Shapley values add up to (score - score without symptoms), per disease
  2. for patients with 3-8 symptoms: exact vs sampled values (how close are they?)
  3. run time per patient

Writes: docs/phase5-worked-examples.md, results/phase5_examples.json,
        results/phase5_sanity.csv, results/phase5_sanity_summary.csv
"""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rarexai.explain import Explainer, render_text  # noqa: E402
from rarexai.features import PairFeaturizer  # noqa: E402
from rarexai.load import Ontology, load_annotations  # noqa: E402
from rarexai.retrieve import KnowledgeBase  # noqa: E402

MODEL_COL = "LightGBM, real train patients"


def patient(cases: pd.DataFrame, case_id: str):
    row = cases.loc[case_id]
    observed = row["observed"].split(";")
    excluded = [x for x in str(row["excluded"]).split(";") if x and x != "nan"]
    return observed, excluded, row["disease_id"], row["pmid"]


def main() -> None:
    onto = Ontology(ROOT / "data" / "hp.obo")
    kb = KnowledgeBase(load_annotations(ROOT / "data" / "phenotype.hpoa", onto), onto)
    explainer = Explainer(kb, PairFeaturizer(kb), lgb.Booster(model_file=str(ROOT / "models" / "lgbm_ranker.txt")))
    cases = pd.read_csv(ROOT / "results" / "cases_clean.csv").set_index("case_id")
    ranks = pd.read_csv(ROOT / "results" / "phase4_val_ranks.csv")
    n_symptoms = ranks["case_id"].map(lambda c: len(cases.loc[c, "observed"].split(";")))

    rules = {
        "A. correct disease ranked 1st": ranks[MODEL_COL] <= 1,
        "B. correct disease ranked 2nd to 5th": (ranks[MODEL_COL] > 1) & (ranks[MODEL_COL] <= 5),
        "C. correct disease ranked worse than 5th": ranks[MODEL_COL] > 5,
        "D. 10 or more symptoms, correct disease in the top 5, a different patient from A": (n_symptoms >= 10) & (ranks[MODEL_COL] <= 5),
    }
    out_md = ["# Phase 5: Worked examples", "",
              "Four real validation patients, picked by a fixed rule (the first patient in "
              "`results/phase4_val_ranks.csv` that fits each description), not because they look good. "
              "Each patient's own paper is hidden from the knowledge base. Scores are the LightGBM "
              "re-ranker's scores; the explanation numbers add up exactly to the score.", ""]
    out_json = {}
    used = set()
    for title, mask in rules.items():
        case_id = ranks.loc[mask & ~ranks["case_id"].isin(used), "case_id"].iloc[0]
        used.add(case_id)
        observed, excluded, true_disease, pmid = patient(cases, case_id)
        t0 = time.time()
        result = explainer.explain(observed, excluded, hide_reference=pmid)
        seconds = time.time() - t0
        rank = float(ranks.loc[ranks.case_id == case_id, MODEL_COL].iloc[0])
        text = render_text(result, onto.names, correct_disease=true_disease)
        header = (f"## {title}\n\nPatient `{case_id}` (paper {pmid}). Correct diagnosis: "
                  f"**{kb.disease_names[true_disease]}** ({true_disease}). "
                  f"Rank of the correct disease in Phase 4: {rank:g}. Explained in {seconds:.1f} s.\n")
        out_md += [header, "```text", text.rstrip(), "```", ""]
        out_json[title] = {"case_id": case_id, "correct_disease": true_disease, "rank": rank,
                           "explanation": result.to_dict()}
        print(f"{title}: {case_id}, rank {rank:g}, {len(observed)} symptoms, {seconds:.1f} s")
    (ROOT / "docs" / "phase5-worked-examples.md").write_text("\n".join(out_md))
    (ROOT / "results" / "phase5_examples.json").write_text(json.dumps(out_json, indent=1))

    print("Sanity checks on 100 random validation patients ...")
    rng = np.random.default_rng(0)
    pick = rng.choice(ranks["case_id"].to_numpy(), size=100, replace=False)
    rows = []
    for case_id in pick:
        observed, excluded, _, pmid = patient(cases, case_id)
        t0 = time.time()
        res = explainer.explain(observed, excluded, hide_reference=pmid)
        seconds = time.time() - t0
        err = max(abs(d.score - (d.score_without_symptoms + sum(c.value for c in d.supporting + d.opposing)))
                  for d in res.diseases)
        row = {"case_id": case_id, "n_symptoms": len(observed), "method": res.diseases[0].method,
               "seconds": seconds, "max_adding_up_error": err,
               "max_std_error": max((c.std_error for d in res.diseases for c in d.supporting + d.opposing),
                                    default=0.0)}
        if 3 <= len(observed) <= 8:   # compare exact with sampled for the top-1 disease
            forced = explainer.explain(observed, excluded, hide_reference=pmid, exact_limit=0)
            a = {c.term: c.value for c in res.diseases[0].supporting + res.diseases[0].opposing}
            b = {c.term: c.value for c in forced.diseases[0].supporting + forced.diseases[0].opposing}
            terms = sorted(set(observed))
            va, vb = [a.get(t, 0.0) for t in terms], [b.get(t, 0.0) for t in terms]
            row.update(exact_vs_sampled_max_abs_diff=float(np.max(np.abs(np.array(va) - np.array(vb)))),
                       exact_vs_sampled_spearman=float(spearmanr(va, vb)[0]) if len(terms) > 2 else np.nan,
                       same_top_symptom=bool(terms[int(np.argmax(va))] == terms[int(np.argmax(vb))]))
        rows.append(row)
    sanity = pd.DataFrame(rows)
    sanity.to_csv(ROOT / "results" / "phase5_sanity.csv", index=False)

    exact = sanity[sanity.method == "exact"]
    summary = pd.DataFrame([
        ("patients checked", len(sanity)),
        ("patients explained with exact Shapley (8 or fewer symptoms)", len(exact)),
        ("patients explained with sampled Shapley (9 or more symptoms)", int((sanity.method != "exact").sum())),
        ("largest adding-up error over all patients and diseases", sanity.max_adding_up_error.max()),
        ("median seconds per patient, exact", exact.seconds.median()),
        ("median seconds per patient, sampled", sanity.loc[sanity.method != "exact", "seconds"].median()),
        ("max seconds per patient", sanity.seconds.max()),
        ("exact vs sampled: patients compared", int(sanity.exact_vs_sampled_max_abs_diff.notna().sum())),
        ("exact vs sampled: median largest difference of one symptom's value", sanity.exact_vs_sampled_max_abs_diff.median()),
        ("exact vs sampled: median Spearman correlation", sanity.exact_vs_sampled_spearman.median()),
        ("exact vs sampled: share of patients with the same top symptom", sanity.same_top_symptom.dropna().mean()),
        ("sampled: median of the largest standard error", sanity.loc[sanity.method != "exact", "max_std_error"].median()),
    ], columns=["check", "value"])
    summary["value"] = summary["value"].map(lambda v: round(float(v), 4))
    summary.to_csv(ROOT / "results" / "phase5_sanity_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
