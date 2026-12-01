"""Explain the top-5 diseases for one patient.

Examples (run scripts/prepare_data.py and scripts/run_phase4.py first):

  # a real patient from Phenopacket-store; their own paper is hidden, as in the evaluation
  python scripts/explain_patient.py --case PMID_23086397_Patient_4

  # a new patient: HPO IDs of observed symptoms, optionally symptoms checked and absent
  python scripts/explain_patient.py --terms HP:0001250,HP:0001263,HP:0000252 --excluded HP:0001252

  # also save the explanation as JSON
  python scripts/explain_patient.py --case PMID_23086397_Patient_4 --json out.json
"""
import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rarexai.explain import Explainer, render_text  # noqa: E402
from rarexai.features import PairFeaturizer  # noqa: E402
from rarexai.load import Ontology, load_annotations  # noqa: E402
from rarexai.retrieve import KnowledgeBase  # noqa: E402


def load_explainer() -> tuple[Explainer, Ontology]:
    onto = Ontology(ROOT / "data" / "hp.obo")
    kb = KnowledgeBase(load_annotations(ROOT / "data" / "phenotype.hpoa", onto), onto)
    booster = lgb.Booster(model_file=str(ROOT / "models" / "lgbm_ranker.txt"))
    return Explainer(kb, PairFeaturizer(kb), booster), onto


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", help="case ID from results/cases_clean.csv")
    ap.add_argument("--terms", help="comma-separated HPO IDs of observed symptoms")
    ap.add_argument("--excluded", default="", help="comma-separated HPO IDs checked and absent")
    ap.add_argument("--json", help="also write the explanation to this JSON file")
    ap.add_argument("--max-items", type=int, default=5, help="symptoms listed per section")
    args = ap.parse_args()
    if bool(args.case) == bool(args.terms):
        ap.error("give exactly one of --case or --terms")

    explainer, onto = load_explainer()
    correct = hide = None
    if args.case:
        cases = pd.read_csv(ROOT / "results" / "cases_clean.csv").set_index("case_id")
        row = cases.loc[args.case]
        observed = row["observed"].split(";")
        excluded = [x for x in str(row["excluded"]).split(";") if x and x != "nan"]
        correct, hide = row["disease_id"], row["pmid"]
        print(f"Real patient {args.case}; paper {hide} is hidden from the knowledge base.\n")
    else:
        observed = [onto.current_id(t.strip()) for t in args.terms.split(",")]
        excluded = [onto.current_id(t.strip()) for t in args.excluded.split(",") if t.strip()]
        if None in observed or None in excluded:
            sys.exit("Unknown or obsolete HPO ID in the input.")
    result = explainer.explain(observed, excluded, hide_reference=hide)
    print(render_text(result, onto.names, correct_disease=correct, max_items=args.max_items))
    if args.json:
        Path(args.json).write_text(json.dumps(result.to_dict(), indent=2))
        print(f"Saved {args.json}")


if __name__ == "__main__":
    main()
