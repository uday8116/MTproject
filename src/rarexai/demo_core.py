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


def load_explainer():
    """Heavy objects, built once: ontology, knowledge base, final model (falls back to the Phase 4 model)."""
    import lightgbm as lgb

    from .explain import Explainer
    from .features import PairFeaturizer
    from .load import Ontology, load_annotations
    from .retrieve import KnowledgeBase

    onto = Ontology(ROOT / "data" / "hp.obo")
    kb = KnowledgeBase(load_annotations(ROOT / "data" / "phenotype.hpoa", onto), onto)
    final = ROOT / "models" / "lgbm_ranker_final.txt"
    choice = ROOT / "results" / "phase7_final_choice.txt"
    fix_zero = shrink = False
    if final.exists() and choice.exists():
        lines = choice.read_text().splitlines()
        fix_zero, shrink = lines[1].endswith("True"), lines[2].endswith("True")
        model = final
    else:
        model = ROOT / "models" / "lgbm_ranker.txt"
    return Explainer(kb, PairFeaturizer(kb, fix_zero, shrink), lgb.Booster(model_file=str(model))), onto
