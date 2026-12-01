"""Step 2: clean the data, build the splits and check the baseline.

Run:  python scripts/prepare_data.py

Writes to results/:
  cleaning_log.csv      what was kept and dropped, with reasons
  data_summary.csv      versions and sizes of everything used
  cases_clean.csv       the clean patient table (one row per patient)
  publication_split.csv which paper is in train / val / test
  baseline_ranks.csv    rank of the correct disease for every patient
  baseline_metrics.csv  top-1/5/10 accuracy and MRR, normal vs leave-one-paper-out
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rarexai.load import CleaningLog, Ontology, hpoa_version, load_annotations, load_cases  # noqa: E402
from rarexai.retrieve import KnowledgeBase, rank_of  # noqa: E402
from rarexai.split import publication_split  # noqa: E402

DATA, RESULTS = ROOT / "data", ROOT / "results"


def metrics(ranks: np.ndarray) -> dict:
    return {"n_cases": len(ranks),
            "top1": (ranks <= 1).mean(), "top5": (ranks <= 5).mean(),
            "top10": (ranks <= 10).mean(), "MRR": (1 / ranks).mean()}


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    log = CleaningLog()

    print("1/5 Loading the HPO tree ...")
    onto = Ontology(DATA / "hp.obo")
    print("2/5 Loading disease annotations ...")
    ann = load_annotations(DATA / "phenotype.hpoa", onto, log)
    print("3/5 Loading patient cases ...")
    kb = KnowledgeBase(ann, onto)
    cases = load_cases(DATA / "phenopackets", onto, set(kb.diseases), log)

    log.table().to_csv(RESULTS / "cleaning_log.csv", index=False)
    out = cases.assign(observed=cases["observed"].str.join(";"),
                       excluded=cases["excluded"].str.join(";"))
    out.to_csv(RESULTS / "cases_clean.csv", index=False)

    print("4/5 Building the publication split ...")
    split = publication_split(cases)
    split.to_csv(RESULTS / "publication_split.csv", index=False)

    pp_versions = sorted({f.split("/")[0] for f in cases["file"]})
    summary = pd.DataFrame([
        ("HPO version (hp.obo)", onto.version),
        ("Annotation version (phenotype.hpoa)", hpoa_version(DATA / "phenotype.hpoa")),
        ("Phenopacket-store release folder", ", ".join(pp_versions)),
        ("Phenotype terms in HPO", len(kb.terms)),
        ("Diseases in knowledge base", len(kb.diseases)),
        ("Clean patient cases", len(cases)),
        ("Diseases among cases", cases["disease_id"].nunique()),
        ("Publications among cases", cases["pmid"].nunique()),
        ("Median observed terms per case", float(cases["observed"].str.len().median())),
        ("Median excluded terms per case", float(cases["excluded"].str.len().median())),
        ("Cases with at least one excluded term", int((cases["excluded"].str.len() > 0).sum())),
    ] + [(f"Cases in {s} split", int(split.loc[split.split == s, "n_cases"].sum()))
         for s in ("train", "val", "test")]
      + [(f"Publications in {s} split", int((split.split == s).sum()))
         for s in ("train", "val", "test")],
        columns=["item", "value"])
    summary.to_csv(RESULTS / "data_summary.csv", index=False)
    print(summary.to_string(index=False))

    print("5/5 Baseline: ranking every case, normal and leave-one-paper-out ...")
    t0 = time.time()
    records = []
    for row in cases.itertuples():
        true = kb.disease_index[row.disease_id]
        normal = rank_of(kb.score_all(row.observed), true)
        lopo = rank_of(kb.score_all(row.observed, hide_reference=row.pmid), true)
        records.append({"case_id": row.case_id, "pmid": row.pmid, "disease_id": row.disease_id,
                        "rank_normal": normal, "rank_lopo": lopo,
                        "disease_fully_hidden": kb.disease_loses_all_annotations(row.disease_id, row.pmid)})
    ranks = pd.DataFrame(records)
    ranks.to_csv(RESULTS / "baseline_ranks.csv", index=False)
    print(f"   {len(ranks)} cases in {time.time() - t0:.0f} s")

    test_pmids = set(split.loc[split.split == "test", "pmid"])
    rows = [
        {"setting": "normal (leaky), all cases", **metrics(ranks["rank_normal"].to_numpy())},
        {"setting": "leave-one-paper-out, all cases", **metrics(ranks["rank_lopo"].to_numpy())},
        {"setting": "leave-one-paper-out, test split only",
         **metrics(ranks.loc[ranks.pmid.isin(test_pmids), "rank_lopo"].to_numpy())},
    ]
    table = pd.DataFrame(rows).round(4)
    table.to_csv(RESULTS / "baseline_metrics.csv", index=False)
    print(table.to_string(index=False))
    print("Cases whose disease has ALL annotations from their own paper:",
          int(ranks["disease_fully_hidden"].sum()))


if __name__ == "__main__":
    main()
