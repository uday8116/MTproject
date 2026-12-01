"""M1: load and clean the HPO tree, the disease annotations and the patient cases.

Three things come out of this module:

* ``Ontology``    the HPO tree: names, parents, ancestors, old-ID -> new-ID map
* ``load_annotations``  a clean table of disease -> HPO term rows
* ``load_cases``  a clean table of real patients from Phenopacket-store

Every item that is dropped during cleaning is counted in a ``CleaningLog``
so the numbers can be reported honestly in the thesis.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd

# The root of all "Phenotypic abnormality" terms. Other branches (inheritance,
# onset, frequency, ...) describe the disease, not the patient's symptoms.
PHENOTYPIC_ABNORMALITY = "HP:0000118"

# Official HPO frequency terms, converted to one number (middle of the range).
FREQUENCY_TERMS = {
    "HP:0040280": 1.00,   # Obligate (100%)
    "HP:0040281": 0.895,  # Very frequent (80-99%)
    "HP:0040282": 0.545,  # Frequent (30-79%)
    "HP:0040283": 0.17,   # Occasional (5-29%)
    "HP:0040284": 0.025,  # Very rare (1-4%)
    "HP:0040285": 0.0,    # Excluded (0%)
}


@dataclass
class CleaningLog:
    """Counts what was kept and dropped, with a reason for each drop."""

    counts: Counter = field(default_factory=Counter)

    def add(self, reason: str, n: int = 1) -> None:
        self.counts[reason] += n

    def table(self) -> pd.DataFrame:
        return (pd.DataFrame(sorted(self.counts.items()), columns=["step", "count"]))


# --------------------------------------------------------------------------
# HPO ontology
# --------------------------------------------------------------------------
class Ontology:
    """The HPO tree, read from hp.obo.

    Only ``is_a`` links are used: they say "term A is a more specific kind of
    term B". Following them upward gives a term's ancestors.
    """

    def __init__(self, obo_path: str | Path):
        self.names: dict[str, str] = {}
        self.parents: dict[str, list[str]] = {}
        self.obsolete: set[str] = set()
        self.replaced_by: dict[str, str] = {}
        self.alt_ids: dict[str, str] = {}
        self.version = ""
        self._read(Path(obo_path))

    def _read(self, path: Path) -> None:
        current = None
        for raw in path.open(encoding="utf-8"):
            line = raw.strip()
            if line.startswith("data-version:"):
                self.version = line.split(":", 1)[1].strip()
            elif line == "[Term]":
                current = None
            elif line.startswith("[") and line.endswith("]"):
                current = None  # e.g. [Typedef]: not a term
            elif line.startswith("id: HP:"):
                current = line[4:].strip()
                self.parents[current] = []
            elif current is None:
                continue
            elif line.startswith("name: "):
                self.names[current] = line[6:]
            elif line.startswith("is_a: "):
                self.parents[current].append(line[6:].split("!")[0].strip())
            elif line.startswith("alt_id: "):
                self.alt_ids[line[8:].strip()] = current
            elif line == "is_obsolete: true":
                self.obsolete.add(current)
            elif line.startswith("replaced_by: "):
                self.replaced_by[current] = line[13:].strip()

    # -- lookups -----------------------------------------------------------
    def current_id(self, term: str) -> str | None:
        """Turn any HPO ID (old, alternative or current) into the current ID.

        Returns None when the term is obsolete with no replacement or unknown.
        """
        term = self.alt_ids.get(term, term)
        for _ in range(5):  # follow replacement chains, at most 5 steps
            if term in self.obsolete:
                if term not in self.replaced_by:
                    return None
                term = self.alt_ids.get(self.replaced_by[term], self.replaced_by[term])
            else:
                break
        return term if term in self.parents and term not in self.obsolete else None

    def ancestors(self, term: str) -> frozenset[str]:
        """The term itself plus every more general term above it."""
        return _ancestors(self, term)

    def is_phenotype(self, term: str) -> bool:
        """True if the term sits under 'Phenotypic abnormality'."""
        return PHENOTYPIC_ABNORMALITY in self.ancestors(term)

    def phenotype_terms(self) -> list[str]:
        return sorted(t for t in self.parents
                      if t not in self.obsolete and self.is_phenotype(t))

    def __hash__(self) -> int:  # lets lru_cache key on the object
        return id(self)


@lru_cache(maxsize=None)
def _ancestors(onto: Ontology, term: str) -> frozenset[str]:
    result = {term}
    for parent in onto.parents.get(term, []):
        result |= _ancestors(onto, parent)
    return frozenset(result)


# --------------------------------------------------------------------------
# Disease annotations (phenotype.hpoa)
# --------------------------------------------------------------------------
def parse_frequency(value) -> float | None:
    """Turn the HPOA frequency column into a number between 0 and 1.

    The column can hold an HPO frequency term, a fraction like 3/7, a
    percentage like 25%, or be empty (returns None = unknown).
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if text in FREQUENCY_TERMS:
        return FREQUENCY_TERMS[text]
    if "/" in text:
        top, bottom = text.split("/", 1)
        return int(top) / int(bottom) if int(bottom) > 0 else None
    if text.endswith("%"):
        return float(text[:-1]) / 100
    return None


def hpoa_version(hpoa_path: str | Path) -> str:
    for line in Path(hpoa_path).open(encoding="utf-8"):
        if line.startswith("#version:"):
            return line.split(":", 1)[1].strip()
        if not line.startswith("#"):
            break
    return ""


def load_annotations(hpoa_path: str | Path, onto: Ontology,
                     log: CleaningLog | None = None) -> pd.DataFrame:
    """Read phenotype.hpoa and keep clean phenotype rows.

    Output columns: disease_id, disease_name, hpo_id, negated (True for
    "NOT" rows), frequency (0-1 or NaN), reference (PMID:/OMIM:/... ID).
    """
    log = log or CleaningLog()
    df = pd.read_csv(hpoa_path, sep="\t", comment="#", dtype=str)
    log.add("annotations: rows in file", len(df))

    df = df[df["aspect"] == "P"]
    log.add("annotations: rows with aspect P (phenotypic abnormality)", len(df))

    df = df.assign(hpo_id=df["hpo_id"].map(onto.current_id))
    dropped = df["hpo_id"].isna().sum()
    log.add("annotations: dropped, obsolete HPO term with no replacement", int(dropped))
    df = df.dropna(subset=["hpo_id"])

    keep = df["hpo_id"].map(onto.is_phenotype)
    log.add("annotations: dropped, term not under Phenotypic abnormality", int((~keep).sum()))
    df = df[keep]

    out = pd.DataFrame({
        "disease_id": df["database_id"],
        "disease_name": df["disease_name"],
        "hpo_id": df["hpo_id"],
        "negated": df["qualifier"].fillna("").eq("NOT"),
        "frequency": df["frequency"].map(parse_frequency),
        "frequency_raw": df["frequency"],   # original text, e.g. "3/7": shows how many patients it rests on
        "reference": df["reference"].fillna(""),
    }).reset_index(drop=True)
    log.add("annotations: clean rows kept", len(out))
    log.add("annotations: diseases kept", out["disease_id"].nunique())
    return out


# --------------------------------------------------------------------------
# Patient cases (Phenopacket-store JSON files)
# --------------------------------------------------------------------------
def load_cases(phenopacket_dir: str | Path, onto: Ontology, known_diseases: set[str],
               log: CleaningLog | None = None) -> pd.DataFrame:
    """Read every phenopacket JSON file and keep usable cases.

    A case is kept when it has exactly one disease, that disease has
    annotations in phenotype.hpoa, and at least one observed phenotype term.

    Output columns: case_id, disease_id, pmid, observed (list of HPO IDs),
    excluded (list of HPO IDs the doctors checked and found absent), file.
    """
    log = log or CleaningLog()
    rows = []
    files = sorted(Path(phenopacket_dir).rglob("*.json"))
    log.add("cases: phenopacket files found", len(files))
    for path in files:
        packet = json.loads(path.read_text(encoding="utf-8"))
        diseases = [d["term"]["id"] for d in packet.get("diseases", [])]
        if len(diseases) != 1:
            log.add("cases: dropped, not exactly one disease")
            continue
        disease = diseases[0]
        if disease not in known_diseases:
            log.add("cases: dropped, disease has no HPO annotations")
            continue

        observed, excluded = [], []
        for feature in packet.get("phenotypicFeatures", []):
            term = onto.current_id(feature["type"]["id"])
            if term is None or not onto.is_phenotype(term):
                log.add("cases: terms dropped (obsolete or not a phenotype)")
                continue
            (excluded if feature.get("excluded") else observed).append(term)
        observed = sorted(set(observed))
        excluded = sorted(set(excluded) - set(observed))
        if not observed:
            log.add("cases: dropped, no observed phenotype terms")
            continue

        refs = packet.get("metaData", {}).get("externalReferences", [])
        pmids = sorted({r["id"] for r in refs if r.get("id", "").startswith("PMID:")})
        if len(pmids) != 1:
            log.add("cases: dropped, not exactly one source publication (PMID)")
            continue

        rows.append({
            "case_id": packet["id"],
            "disease_id": disease,
            "pmid": pmids[0],
            "observed": observed,
            "excluded": excluded,
            "file": str(path.relative_to(phenopacket_dir)),
        })
    cases = pd.DataFrame(rows)
    log.add("cases: kept", len(cases))
    if len(cases):
        log.add("cases: distinct diseases kept", cases["disease_id"].nunique())
        log.add("cases: distinct publications kept", cases["pmid"].nunique())
    return cases
