"""Step 3 (optional): look at one patient and their top 5 diseases.

Run:  python scripts/show_one_case.py            (first patient)
      python scripts/show_one_case.py PMID_23086397_Patient_4
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rarexai.load import Ontology, load_annotations  # noqa: E402
from rarexai.retrieve import KnowledgeBase, rank_of  # noqa: E402

onto = Ontology(ROOT / "data" / "hp.obo")
kb = KnowledgeBase(load_annotations(ROOT / "data" / "phenotype.hpoa", onto), onto)
cases = pd.read_csv(ROOT / "results" / "cases_clean.csv")
case = cases[cases.case_id == sys.argv[1]].iloc[0] if len(sys.argv) > 1 else cases.iloc[0]
terms = case.observed.split(";")

print(f"Patient {case.case_id}  (paper {case.pmid})")
print(f"Correct diagnosis: {case.disease_id} {kb.disease_names[case.disease_id]}")
print("Observed symptoms:")
for t in terms:
    print(f"  {t}  {onto.names[t]}")
print("\nTop 5, normal setting:")
print(kb.top_k(terms).to_string(index=False))
print(f"\nTop 5, leave-one-paper-out (annotations from {case.pmid} hidden):")
print(kb.top_k(terms, hide_reference=case.pmid).to_string(index=False))

true = kb.disease_index[case.disease_id]
print(f"\nRank of the correct disease: normal {rank_of(kb.score_all(terms), true):g}, "
      f"leave-one-paper-out {rank_of(kb.score_all(terms, hide_reference=case.pmid), true):g} "
      f"(out of {len(kb.diseases)} diseases)")
