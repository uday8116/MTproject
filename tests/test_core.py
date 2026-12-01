"""Small tests on a toy ontology. Run with:  pytest -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rarexai.load import Ontology, load_annotations, load_cases, parse_frequency  # noqa: E402
from rarexai.retrieve import KnowledgeBase, rank_of  # noqa: E402
from rarexai.split import annotations_without, publication_split  # noqa: E402

# Toy tree:  HP:0000001 (All) > HP:0000118 (Phenotypic abnormality)
#            > HP:0000002 (Nervous)  > HP:0000003 (Seizure), HP:0000004 (Delay)
#            > HP:0000005 (Eye)      > HP:0000006 (Cataract)
#            HP:0000009 is obsolete, replaced by HP:0000003; HP:0000010 is an alt_id of HP:0000006
OBO = """format-version: 1.2
data-version: hp/releases/test

[Term]
id: HP:0000001
name: All

[Term]
id: HP:0000118
name: Phenotypic abnormality
is_a: HP:0000001 ! All

[Term]
id: HP:0000002
name: Nervous
is_a: HP:0000118

[Term]
id: HP:0000003
name: Seizure
is_a: HP:0000002

[Term]
id: HP:0000004
name: Delay
is_a: HP:0000002

[Term]
id: HP:0000005
name: Eye
is_a: HP:0000118

[Term]
id: HP:0000006
name: Cataract
alt_id: HP:0000010
is_a: HP:0000005

[Term]
id: HP:0000009
name: Old seizure term
is_obsolete: true
replaced_by: HP:0000003
"""

HPOA = """#version: test
database_id\tdisease_name\tqualifier\thpo_id\treference\tevidence\tonset\tfrequency\tsex\tmodifier\taspect\tbiocuration
OMIM:1\tEpilepsy A\t\tHP:0000003\tPMID:111\tPCS\t\tHP:0040281\t\t\tP\tx
OMIM:1\tEpilepsy A\t\tHP:0000004\tOMIM:1\tTAS\t\t3/4\t\t\tP\tx
OMIM:2\tEye B\t\tHP:0000006\tOMIM:2\tTAS\t\t50%\t\t\tP\tx
OMIM:2\tEye B\tNOT\tHP:0000003\tOMIM:2\tTAS\t\t\t\t\tP\tx
OMIM:3\tOnly from paper\t\tHP:0000003\tPMID:111\tPCS\t\t\t\t\tP\tx
OMIM:2\tEye B\t\tHP:0000001\tOMIM:2\tTAS\t\t\t\t\tI\tx
"""


def make(tmp_path):
    (tmp_path / "hp.obo").write_text(OBO)
    (tmp_path / "phenotype.hpoa").write_text(HPOA)
    onto = Ontology(tmp_path / "hp.obo")
    ann = load_annotations(tmp_path / "phenotype.hpoa", onto)
    return onto, ann


def test_ontology(tmp_path):
    onto, _ = make(tmp_path)
    assert onto.version == "hp/releases/test"
    assert onto.ancestors("HP:0000003") == {"HP:0000003", "HP:0000002", "HP:0000118", "HP:0000001"}
    assert onto.current_id("HP:0000009") == "HP:0000003"   # obsolete -> replacement
    assert onto.current_id("HP:0000010") == "HP:0000006"   # alt_id -> main id
    assert onto.current_id("HP:9999999") is None
    assert not onto.is_phenotype("HP:0000001")


def test_frequency():
    assert parse_frequency("HP:0040281") == 0.895
    assert parse_frequency("3/4") == 0.75
    assert parse_frequency("50%") == 0.5
    assert parse_frequency(float("nan")) is None


def test_annotations(tmp_path):
    _, ann = make(tmp_path)
    assert len(ann) == 5                      # the aspect I row is dropped
    assert ann["negated"].sum() == 1


def test_ranking_and_lopo(tmp_path):
    onto, ann = make(tmp_path)
    kb = KnowledgeBase(ann, onto)
    s = kb.score_all(["HP:0000003", "HP:0000004"])
    assert kb.diseases[int(np.argmax(s))] == "OMIM:1"
    # hiding PMID:111 leaves OMIM:3 with nothing, and OMIM:1 with only Delay
    hidden = kb.score_all(["HP:0000003"], hide_reference="PMID:111")
    assert hidden[kb.disease_index["OMIM:3"]] == 0
    assert hidden[kb.disease_index["OMIM:1"]] < s[kb.disease_index["OMIM:1"]] * 2
    assert kb.disease_loses_all_annotations("OMIM:3", "PMID:111")
    assert len(annotations_without(ann, ["PMID:111"])) == 3


def test_rank_ties():
    assert rank_of(np.array([1.0, 1.0, 0.5]), 0) == 1.5   # tie shares rank 1 and 2
    assert rank_of(np.array([0.2, 1.0, 0.5]), 0) == 3


def test_cases_and_split(tmp_path):
    onto, ann = make(tmp_path)
    pp = tmp_path / "pp"
    pp.mkdir()
    for i, (dis, pmid) in enumerate([("OMIM:1", "PMID:111"), ("OMIM:1", "PMID:222"),
                                     ("OMIM:99", "PMID:333")]):
        packet = {"id": f"c{i}", "diseases": [{"term": {"id": dis}}],
                  "phenotypicFeatures": [{"type": {"id": "HP:0000009"}},
                                         {"type": {"id": "HP:0000006"}, "excluded": True}],
                  "metaData": {"externalReferences": [{"id": pmid}]}}
        (pp / f"c{i}.json").write_text(json.dumps(packet))
    cases = load_cases(pp, onto, set(ann["disease_id"]))
    assert len(cases) == 2                                   # OMIM:99 is unknown
    assert cases.iloc[0]["observed"] == ["HP:0000003"]       # obsolete term mapped
    assert cases.iloc[0]["excluded"] == ["HP:0000006"]
    split = publication_split(cases, train=0.5, val=0.0)
    assert set(split["pmid"]) == {"PMID:111", "PMID:222"}
    assert split["pmid"].is_unique
