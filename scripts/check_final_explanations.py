"""Check that the final model's explanations still add up to its score (50 validation patients)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rarexai.demo_core import load_explainer  # noqa: E402

ex, _ = load_explainer()
cases = pd.read_csv(ROOT / "results" / "cases_clean.csv").set_index("case_id")
val = pd.read_csv(ROOT / "results" / "phase4_val_ranks.csv")["case_id"].to_numpy()
pick = np.random.default_rng(0).choice(val, size=50, replace=False)
worst = 0.0
for c in pick:
    r = cases.loc[c]
    exc = [x for x in str(r["excluded"]).split(";") if x and x != "nan"]
    res = ex.explain(r["observed"].split(";")[:14], exc, hide_reference=r["pmid"])
    for d in res.diseases:
        worst = max(worst, abs(d.score - (d.score_without_symptoms + sum(x.value for x in d.supporting + d.opposing))))
print(f"largest adding-up error over 50 patients x 5 diseases: {worst:.2e}")
pd.Series({"patients": 50, "largest_adding_up_error": worst}).to_csv(ROOT / "results" / "phase7b_adding_up_check.csv")
