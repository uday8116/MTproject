"""M9: the parts of the demo that are not screen layout (so they can be tested)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def search_terms(names: dict[str, str], query: str, limit: int = 15) -> list[tuple[str, str]]:
    """HPO terms whose name contains every word of the query (shortest names first)."""
    words = [w for w in query.lower().split() if w]
    if not words:
        return []
    hits = [(t, n) for t, n in names.items() if t.startswith("HP:") and all(w in n.lower() for w in words)]
    return sorted(hits, key=lambda x: (len(x[1]), x[1]))[:limit]


def parse_term_ids(text: str, names: dict[str, str]) -> tuple[list[str], list[str]]:
    """Split pasted text such as "HP:0001250, HP:0001263" into (known ids, unknown ids)."""
    ids = [x.strip().upper() for x in text.replace("\n", ",").replace(";", ",").split(",") if x.strip()]
    return [i for i in dict.fromkeys(ids) if i in names], [i for i in dict.fromkeys(ids) if i not in names]


def load_prior() -> dict:
    """disease -> {paper -> number of patients} from the TRAINING papers (used by the disease-prior feature)."""
    import pandas as pd
    cases = pd.read_csv(ROOT / "results" / "cases_clean.csv")
    split = pd.read_csv(ROOT / "results" / "publication_split.csv")
    cases = cases.merge(split[["pmid", "split"]], on="pmid")
    cases = cases[cases.split == "train"]
    return {d: g.groupby("pmid").size().to_dict() for d, g in cases.groupby("disease_id")}


def load_explainer():
    """Heavy objects, built once: ontology, knowledge base, final model.

    Uses the Phase 7b model (models/final_config.json) when present, else the Phase 4 model.
    """
    import json

    import lightgbm as lgb

    from .explain import Explainer
    from .features import PairFeaturizer
    from .load import Ontology, load_annotations
    from .rerank import EnsembleBooster
    from .retrieve import KnowledgeBase

    onto = Ontology(ROOT / "data" / "hp.obo")
    kb = KnowledgeBase(load_annotations(ROOT / "data" / "phenotype.hpoa", onto), onto)
    cfg_path = ROOT / "models" / "final_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        fz = PairFeaturizer(kb, extra=cfg["extra"], prior=load_prior() if cfg["extra"] else None)
        booster = EnsembleBooster.load(ROOT / "models" / "final_ensemble")
        return Explainer(kb, fz, booster, k=cfg["k"]), onto
    return Explainer(kb, PairFeaturizer(kb), lgb.Booster(model_file=str(ROOT / "models" / "lgbm_ranker.txt"))), onto
