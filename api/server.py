"""Small local API that lets the React front end call OUR model.

Run from the repository root:   uvicorn api.server:app --host 127.0.0.1 --port 8000

It wraps the same Explainer used by the Streamlit demo (final LightGBM model, Shapley explanations) and the
Phase 3 information-content baseline. It does not change the model or any reported number.
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
import sys
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rarexai.demo_core import load_explainer  # noqa: E402
from rarexai.explain import _how  # noqa: E402

API = "/api/v1"
DISCLAIMER = ("Research-only candidate prioritization. Scores are not calibrated disease probabilities "
              "and must not be used for diagnosis or treatment.")
METHODS = ["lightgbm", "baseline"]
PRESENT = ("confirmed_present", "suspected_present")

app = FastAPI(title="RareGenXAI local API (MTproject model)", version="1.0")
_lock = threading.Lock()
_state: dict = {}


def S():
    with _lock:
        if not _state:
            explainer, onto = load_explainer()
            _state.update(explainer=explainer, onto=onto, kb=explainer.kb)
            _state["synonyms"] = _read_synonyms(onto)
    return _state


def _read_synonyms(onto) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    cur = None
    for line in (ROOT / "data" / "hp.obo").read_text().splitlines():
        if line.startswith("id: HP:"):
            cur = line[4:].strip()
        elif line.startswith("synonym:") and cur in onto.names:
            m = re.match(r'synonym: "(.+?)"', line)
            if m:
                out.setdefault(cur, []).append(m.group(1))
    return out


def sha(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


@lru_cache(maxsize=1)
def model_hash() -> str:
    h = hashlib.sha256()
    for p in sorted((ROOT / "models").rglob("*")):
        if p.is_file() and p.suffix in {".txt", ".json", ".lgb", ".model"}:
            h.update(p.name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()


@lru_cache(maxsize=1)
def knowledge_hash() -> str:
    h = hashlib.sha256()
    for name in ("hp.obo", "phenotype.hpoa"):
        h.update(sha(ROOT / "data" / name).encode())
    return h.hexdigest()


def db():
    path = ROOT / "db" / "mtproject.sqlite"
    if not path.exists():
        raise HTTPException(503, "Local database not built. Run: python scripts/build_local_db.py")
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


# ------------------------------------------------------------------ request models
class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hpo_id: str = Field(pattern=r"^HP:\d{7}$")
    status: str


class RankRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    observations: list[Observation] = Field(min_length=1, max_length=20)
    method: str = "lightgbm"
    top_k: int = Field(default=5, ge=1, le=20)
    candidates: int = Field(default=40, ge=1, le=100)
    quality: bool = True


class ExplainRequest(RankRequest):
    disease_id: str


def split_obs(req: RankRequest):
    if req.method not in METHODS:
        raise HTTPException(422, f"Unknown method {req.method}")
    st = S()
    seen = set()
    observed, excluded, status = [], [], {}
    for o in req.observations:
        if o.hpo_id in seen:
            raise HTTPException(422, "Each HPO ID may appear only once")
        seen.add(o.hpo_id)
        if o.hpo_id not in st["onto"].names:
            raise HTTPException(422, f"Unknown HPO id {o.hpo_id}")
        status[o.hpo_id] = o.status
        if o.status in PRESENT:
            observed.append(o.hpo_id)
        elif o.status == "confirmed_absent":
            excluded.append(o.hpo_id)
    if not observed:
        raise HTTPException(422, "At least one present or suspected phenotype is required")
    return sorted(observed), excluded, status


def match_info(term: str, disease: str) -> dict:
    st = S()
    ex = st["explainer"]
    return ex.describe_match(term, ex.fz.profile(disease, None))


def relation(kind: str) -> str:
    return "exact" if kind == "exact" else ("none" if kind == "none" else "ontology_related")


def match_value(term: str, info: dict) -> float:
    if info["kind"] == "none":
        return 0.0
    if info["kind"] == "exact":
        return 1.0
    ic = S()["explainer"].fz.ic.get(term, 0.0) or 1.0
    return float(min(1.0, max(0.0, info["ic"] / ic)))


# ------------------------------------------------------------------ system / knowledge
@app.get(API + "/health")
def health():
    return {"status": "ok"}


@app.get(API + "/ready")
def ready():
    st = S()
    return {"status": "ready", "diseases": len(st["kb"].diseases), "hpo_terms": len(st["onto"].names)}


@app.get(API + "/knowledge/stats")
def stats():
    st = S()
    data = ROOT / "data"
    sources = [{"filename": n, "source_url": u, "sha256": sha(data / n), "byte_count": (data / n).stat().st_size}
               for n, u in (("hp.obo", "https://github.com/obophenotype/human-phenotype-ontology"),
                            ("phenotype.hpoa", "https://hpo.jax.org"))]
    cases = pd.read_csv(ROOT / "results" / "cases_clean.csv", usecols=["case_id", "disease_id"])
    return {"counts": {"diseases": len(st["kb"].diseases),
                       "hpo_terms": sum(1 for t in st["onto"].names if t.startswith("HP:")),
                       "patients": int(len(cases)), "patient_diseases": int(cases.disease_id.nunique())},
            "schema_version": "mtproject-1", "sources": sources}


@app.get(API + "/models")
def models():
    return {"status": "available", "methods": METHODS, "model_sha256": model_hash(),
            "warning": "Research model; ranking scores are NOT disease probabilities"}


@app.get(API + "/evaluation")
def evaluation():
    """The reported test numbers, read from the results files (never typed in)."""
    m = pd.read_csv(ROOT / "results" / "phase7b_test_metrics.csv").set_index("step")
    rb = pd.read_csv(ROOT / "results" / "rarebench_metrics.csv")
    rows = []
    for step, kind in (("Phase 3 baseline", "Information-content baseline"),
                       ("Phase 4 model (first test use, Phase 7)", "LightGBM, first model"),
                       ("New model, step C (second test use)", "LightGBM, final model")):
        r = m.loc[step]
        rows.append({"id": step, "label": step.replace(" (first test use, Phase 7)", "").replace(
            "New model, step C (second test use)", "Final LightGBM model"), "kind": kind,
            "top1": float(r.top1) * 100, "top5": float(r.top5) * 100, "mrr": float(r.MRR),
            "top1_ci": r.top1_ci, "top5_ci": r.top5_ci})
    return {"cases": 2073, "papers": 373, "rows": rows, "rarebench_rows": rb.fillna("").to_dict("records")}


@app.get(API + "/phenotypes/search")
def phenotype_search(q: str = Query(min_length=1), limit: int = 12):
    st = S()
    names, syn = st["onto"].names, st["synonyms"]
    qs = q.strip().lower()
    words = qs.split()
    hits = []
    for t, n in names.items():
        if not t.startswith("HP:"):
            continue
        if qs.startswith("hp:"):
            if t.lower().startswith(qs):
                hits.append((0, len(n), t, n))
            continue
        hay = [n] + syn.get(t, [])
        for h in hay:
            hl = h.lower()
            if all(w in hl for w in words):
                hits.append((0 if hl.startswith(words[0]) else 1, len(h), t, n))
                break
    hits.sort()
    return [{"hpo_id": t, "name": n, "is_obsolete": 0} for _, _, t, n in hits[:limit]]


@app.get(API + "/phenotypes/{hpo_id}")
def phenotype(hpo_id: str):
    names = S()["onto"].names
    if hpo_id not in names:
        raise HTTPException(404, "Unknown HPO id")
    return {"hpo_id": hpo_id, "name": names[hpo_id], "definition": "", "is_obsolete": 0}


@app.get(API + "/diseases/search")
def disease_search(q: str = Query(min_length=1), limit: int = 25):
    kb = S()["kb"]
    words = q.lower().split()
    hits = [(len(kb.disease_names.get(d, d)), d) for d in kb.diseases
            if all(w in (kb.disease_names.get(d, "") + " " + d).lower() for w in words)]
    hits.sort()
    return [{"disease_id": d, "name": kb.disease_names.get(d, d)} for _, d in hits[:limit]]


@app.get(API + "/diseases/{disease_id}")
def disease(disease_id: str):
    st = S()
    if disease_id not in st["kb"].disease_index:
        raise HTTPException(404, "Disease not found")
    names = st["onto"].names
    con = db()
    try:
        rows = con.execute("select hpo_id, qualifier, reference, evidence, onset, frequency, sex, modifier, aspect, "
                           "biocuration from disease_phenotypes where database_id=?", (disease_id,)).fetchall()
    finally:
        con.close()
    return {"disease_id": disease_id, "name": st["kb"].disease_names.get(disease_id, disease_id),
            "phenotypes": [{"hpo_id": r[0], "hpo_name": names.get(r[0], r[0]),
                            "is_negated": 1 if (r[1] or "").upper() == "NOT" else 0,
                            "frequency": r[5] or "", "evidence_code": r[3] or "", "reference_id": r[2] or "",
                            "onset": r[4] or "", "sex": r[6] or "", "modifier": r[7] or "", "aspect": r[8] or "",
                            "biocuration": r[9] or ""} for r in rows]}


# ------------------------------------------------------------------ ranking
_cache: dict = {}


def full_explanation(observed, excluded, n):
    key = (tuple(observed), tuple(excluded), n)
    if key not in _cache:
        if len(_cache) > 64:
            _cache.clear()
        _cache[key] = S()["explainer"].explain(observed, excluded, n=n)
    return _cache[key]


def evidence_rows(observed, excluded, status, contrib=None, disease=None):
    rows = []
    mx = max([abs(v) for v in (contrib or {}).values()] or [1.0]) or 1.0
    for t, s in status.items():
        if s == "unknown":
            continue
        row = {"hpo_id": t, "name": S()["onto"].names.get(t, t), "status": s}
        if contrib is not None and t in contrib:
            row["contribution"] = contrib[t]
            row["match"] = min(1.0, abs(contrib[t]) / mx)
        elif disease is not None and s in PRESENT:
            row["match"] = match_value(t, match_info(t, disease))
        rows.append(row)
    return rows


@app.post(API + "/rank")
def rank(req: RankRequest):
    st = S()
    observed, excluded, status = split_obs(req)
    kb = st["kb"]
    results = []
    if req.method == "lightgbm":
        if req.top_k <= 5:
            exp = full_explanation(observed, excluded, req.top_k)
            for d in exp.diseases:
                contrib = {c.term: c.value for c in d.supporting + d.opposing}
                for c in d.unexplained:
                    contrib.setdefault(c.term, c.value)
                results.append({
                    "disease_id": d.disease_id, "disease_name": d.disease_name, "score": d.score,
                    "matched_hpo": [t for t in observed if match_info(t, d.disease_id)["kind"] == "exact"],
                    "evidence": evidence_rows(observed, excluded, status, contrib),
                    "missing": [{"hpo_id": m.term, "name": m.name, "frequency_text": m.frequency_text,
                                 "status": m.status} for m in d.missing[:5]],
                    "supporting_text": [{"name": c.name, "value": c.value, "how": _how(c)} for c in d.supporting[:5]],
                    "summary": summarise(d, len(observed))})
        else:
            for d_idx, score in st["explainer"].top_diseases(observed, excluded, req.top_k):
                did = kb.diseases[d_idx]
                results.append({"disease_id": did, "disease_name": kb.disease_names[did], "score": score,
                                "matched_hpo": [t for t in observed if match_info(t, did)["kind"] == "exact"],
                                "evidence": evidence_rows(observed, excluded, status, None, did)})
        etype = "per_phenotype_score_contributions"
        mh = model_hash()
    else:
        scores = kb.score_all(observed)
        order = np.argsort(-scores, kind="stable")[:req.top_k]
        for i in order:
            if scores[i] <= 0:
                continue
            did = kb.diseases[int(i)]
            results.append({"disease_id": did, "disease_name": kb.disease_names[did], "score": float(scores[i]),
                            "matched_hpo": [t for t in observed if match_info(t, did)["kind"] == "exact"],
                            "evidence": evidence_rows(observed, excluded, status, None, did)})
        etype = "matched_terms_and_feature_values"
        mh = None
    return {"method": req.method, "knowledge_manifest_sha256": knowledge_hash(), "requested_count": len(status),
            "results": results, "explanation_type": etype, "model_sha256": mh, "disclaimer": DISCLAIMER}


def summarise(d, n_symptoms: int) -> str:
    if d.supporting:
        txt = (f"{d.disease_name} is ranked #{d.rank}. {len(d.supporting)} of the {n_symptoms} symptoms count in "
               f"its favour, mostly “{d.supporting[0].name}”.")
    else:
        txt = f"{d.disease_name} is ranked #{d.rank}, but none of the entered symptoms clearly supports it."
    if d.missing:
        txt += " Symptoms usually seen in this disease that are not recorded: " + ", ".join(
            m.name for m in d.missing[:3]) + "."
    return txt


@app.post(API + "/explain")
def explain(req: ExplainRequest):
    st = S()
    observed, excluded, status = split_obs(req)
    ex, kb = st["explainer"], st["kb"]
    if req.disease_id not in kb.disease_index:
        raise HTTPException(404, "Disease candidate not found")
    d_idx = kb.disease_index[req.disease_id]
    base = {"method": req.method, "knowledge_manifest_sha256": knowledge_hash(), "disease_id": req.disease_id,
            "disease_name": kb.disease_names[req.disease_id], "disclaimer": DISCLAIMER}
    if req.method == "lightgbm":
        game = ex.game(observed, excluded, [d_idx])
        phi, se, method = game.shapley(seed=ex.seed)
        empty = float(game.value(0)[0])
        full = float(game.value(game.full)[0])
        evidence = []
        for i, t in enumerate(observed):
            info = match_info(t, req.disease_id)
            evidence.append({"hpo_id": t, "status": status[t], "relation": relation(info["kind"]),
                             "best_disease_hpo_id": info["matched"], "shared_ancestor_hpo_id": info["shared"],
                             "match": match_value(t, info), "contribution": float(phi[i, 0])})
        for t in excluded:
            evidence.append({"hpo_id": t, "status": "confirmed_absent", "relation": "none", "match": 0.0,
                             "contribution": 0.0})
        return {**base, "explanation_type": "signed_ontology_contributions", "evidence": evidence,
                "reconstructed_baseline_score": float(sum(e["contribution"] for e in evidence)),
                "score": full, "score_without_symptoms": empty, "value_method": method,
                "model_sha256": model_hash()}
    evidence = []
    for t in observed:
        info = match_info(t, req.disease_id)
        evidence.append({"hpo_id": t, "status": status[t], "relation": relation(info["kind"]),
                         "best_disease_hpo_id": info["matched"], "shared_ancestor_hpo_id": info["shared"],
                         "match": match_value(t, info)})
    for t in excluded:
        evidence.append({"hpo_id": t, "status": "confirmed_absent", "relation": "none", "match": 0.0})
    return {**base, "explanation_type": "ontology_context_not_ml_attribution", "evidence": evidence,
            "reconstructed_baseline_score": None, "model_sha256": None}
