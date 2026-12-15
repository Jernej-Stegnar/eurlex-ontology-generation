"""BACKLOG item 8: alternative conditions of one rule as an ODRL logical constraint (off by default)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from rdflib import Graph
from rdflib.namespace import RDF

from eurlex_ontology_generation.ontology_build import graph_check as GC
from eurlex_ontology_generation.ontology_build import pipeline_graph as PG
from eurlex_ontology_generation.ontology_build.schema import schema_graph
from eurlex_ontology_generation.pipelines.ontology_generation import nodes
from eurlex_ontology_generation.postpass.common import Chunk
from eurlex_ontology_generation.utils.constraint_groups import (
    clean_groups,
    split_groups,
)
from eurlex_ontology_generation.utils.ontology_normalize import normalize_chunk_ontology
from eurlex_ontology_generation.utils.ontology_schema import build_ontology_model
from eurlex_ontology_generation.utils.rdf_export import ODRL, export_rdf
from eurlex_ontology_generation.utils.rdf_validate import (
    RESOURCES_DIR,
    reasoner_check,
    validate_graph,
)
from eurlex_ontology_generation.utils.vocabulary import (
    DEFAULT_VOCABULARY_PATH,
    load_vocabulary,
)

TWO, THREE = 2, 3  # members of one alternative group; constraints on the test rule


def _c(value: str, group: int | None = None) -> dict:
    c = {
        "left_operand": "condition",
        "operator": "eq",
        "right_operand": value,
        "unit": "",
    }
    if group is not None:
        c["group"] = group
    return c


@pytest.fixture
def vocab_on(tmp_path: Path) -> str:
    """A copy of the packaged vocabulary with constraints.groups switched on."""
    raw = yaml.safe_load(DEFAULT_VOCABULARY_PATH.read_text(encoding="utf-8"))
    raw["constraints"]["groups"] = True
    path = tmp_path / "vocabulary_groups.yml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return str(path)


# ------------------------------------------------------------------------------------------- helpers
def test_clean_groups_keeps_shared_numbers_and_drops_singletons():
    out = clean_groups([_c("a", 3), _c("b"), _c("c", 3), _c("d", 5), _c("e", 0)])
    assert [c.get("group") for c in out] == [1, None, 1, None, None]
    assert all("group" not in c for c in clean_groups([_c("a"), _c("b")]))
    # bool is not a group
    assert clean_groups([_c("a", True), _c("b", True)]) == [_c("a"), _c("b")]


def test_split_groups_gives_singles_and_alternative_lists_in_order():
    out = split_groups(
        [_c("x"), _c("a", 2), _c("y"), _c("b", 2), _c("c", 4), _c("d", 4)]
    )
    assert out == [_c("x"), [_c("a", 1), _c("b", 1)], _c("y"), [_c("c", 2), _c("d", 2)]]
    assert split_groups([_c("x"), _c("y")]) == [_c("x"), _c("y")]


# -------------------------------------------------------------------------------------------- schema
def _constraint_props(vocabulary_path: str | None) -> dict:
    schema = build_ontology_model(vocabulary_path).model_json_schema()
    return schema["$defs"]["Constraint"]["properties"]


def test_switch_is_off_in_the_packaged_vocabulary():
    assert load_vocabulary().constraint_groups is False
    raw = yaml.safe_load(DEFAULT_VOCABULARY_PATH.read_text(encoding="utf-8"))
    assert raw["constraints"]["groups"] is False


def test_schema_has_group_only_when_switched_on(vocab_on):
    assert "group" not in _constraint_props(None)
    assert "group" in _constraint_props(vocab_on)
    fields = build_ontology_model(None, ("constraint_groups",)).model_fields
    assert "eo_statements" not in fields


# ------------------------------------------------------------------------------------------ normalise
def _onto(constraints: list[dict]) -> dict:
    return {
        "ontology_name": "t",
        "description": "",
        "odrl_alignment": {},
        "classes": [
            {
                "name": "Authority",
                "type": "Party",
                "is_a": "EUBody",
                "kind": "individual",
                "description": "x",
            }
        ],
        "relationships": [],
        "rights_model": {
            "permissions": [],
            "prohibitions": [],
            "duties": [
                {
                    "action": "publish",
                    "action_label": "publish_report",
                    "party": "Authority",
                    "constraints": constraints,
                }
            ],
        },
        "legal_patterns": [],
        "example_instances": [],
    }


def test_normaliser_keeps_groups_and_leaves_ungrouped_output_unchanged():
    out, _ = normalize_chunk_ontology(
        _onto([_c("on Monday", 1), _c("on Tuesday", 1), _c("in writing", 2)])
    )
    cons = out["rights_model"]["duties"][0]["constraints"]
    assert [c.get("group") for c in cons] == [1, 1, None]
    plain, _ = normalize_chunk_ontology(_onto([_c("on Monday"), _c("in writing")]))
    plain_cons = plain["rights_model"]["duties"][0]["constraints"]
    assert all("group" not in c for c in plain_cons)


# ----------------------------------------------------------------------------------------- RDF export
REFINED = {
    "classes": [
        {
            "name": "Authority",
            "type": "Party",
            "description": "",
            "support": {"chunks": 1},
        }
    ],
    "relationships": [],
    "rights_model": {
        "permissions": [],
        "prohibitions": [],
        "duties": [
            {
                "action": "publish",
                "party": "Authority",
                "constraints": [
                    _c("on Monday", 1),
                    _c("on Tuesday", 1),
                    _c("in writing"),
                ],
                "support": {"chunks": 1},
            }
        ],
    },
}


def _logical(g: Graph) -> list:
    return list(g.subjects(RDF.type, ODRL.LogicalConstraint))


def test_export_writes_one_logical_or_and_passes_shapes_and_hermit():
    g, stats = export_rdf(json.loads(json.dumps(REFINED)))
    (lc,) = _logical(g)
    members = list(g.objects(lc, ODRL["or"]))
    assert len(members) == TWO
    assert all((m, RDF.type, ODRL.Constraint) in g for m in members)
    rule = next(g.subjects(ODRL.constraint, lc))
    # the group + "in writing"
    assert len(list(g.objects(rule, ODRL.constraint))) == TWO
    assert stats["constraints"] == THREE
    for shapes in (None, str(RESOURCES_DIR / "shapes_eo_extension.ttl")):
        _, _, summary = validate_graph(g, shapes)
        assert summary.get("violations", 0) == 0, summary
    ok = reasoner_check(g)
    assert ok["available"], ok.get("reason")
    assert ok["consistent"] and not ok["unsatisfiable_classes"]


def test_export_without_groups_writes_no_logical_constraint():
    plain = json.loads(json.dumps(REFINED))
    for c in plain["rights_model"]["duties"][0]["constraints"]:
        c.pop("group", None)
    g, stats = export_rdf(plain)
    assert not _logical(g)
    assert stats["constraints"] == THREE
    rule = next(iter(g.subjects(ODRL.constraint, None)))
    assert len(list(g.objects(rule, ODRL.constraint))) == THREE


# ----------------------------------------------------------------------------------- pipeline graph
CELEX = "32099R0002"
TEXT = "Article 1\nThe Authority shall publish the report on Monday or on Tuesday.\n"


def test_pipeline_graph_writes_the_group_and_graph_check_passes(tmp_path: Path):
    src = tmp_path / "source"
    src.mkdir()
    (src / f"{CELEX}.txt").write_text(TEXT, encoding="utf-8")
    accepted = tmp_path / "accepted"
    accepted.mkdir()
    schema_graph().serialize(accepted / "l0_schema.ttl", format="turtle")
    rule = {
        "action": "publish",
        "action_label": "publish_report",
        "action_object": "the report",
        "party": "Authority",
        "asset": "",
        "provision": "article",
        "constraints": [_c("on Monday", 1), _c("on Tuesday", 1)],
        "evidence": "The Authority shall publish the report on Monday or on Tuesday.",
    }
    onto = {
        "classes": [
            {
                "name": "Authority",
                "type": "Party",
                "is_a": "EUBody",
                "kind": "individual",
            }
        ],
        "relationships": [],
        "rights_model": {"permissions": [], "prohibitions": [], "duties": [rule]},
    }
    out = tmp_path / "build"
    PG.write_build(
        [Chunk(f"{CELEX}_0", CELEX, TEXT, onto, "revision")],
        out,
        [src],
        accepted=accepted,
        about={"run": "test"},
    )
    g = Graph().parse(out / f"{CELEX}.ttl")
    (lc,) = _logical(g)
    assert len(list(g.objects(lc, ODRL["or"]))) == TWO
    assert GC.main(["--build", str(out), "--sources", str(src)]) == 0
    rep = json.loads((out / GC.REPORT).read_text(encoding="utf-8"))
    assert rep["passed"] and rep["hermit"]["consistent"] is True


def _generation_call(monkeypatch, vocabulary_path: str | None) -> dict:
    """The system prompt and schema the generation node sends (the fake call stops it)."""
    seen = {}

    def fake_chat(*args, schema_model=None, **kw):
        # positional: backend, model, system prompt, user prompt, temperature
        seen["system"], seen["schema"] = args[2], schema_model
        raise RuntimeError("stop after the first call")

    monkeypatch.setattr(nodes, "llm_chat", fake_chat)
    chunks = pd.DataFrame(
        [
            {
                "chunk_id": f"{CELEX}_0",
                "CELEX": CELEX,
                "chunk_text": TEXT,
                "segments": None,
            }
        ]
    )
    nodes.generate_partial_ontologies(
        chunks,
        0,
        "m",
        0.0,
        "SYSTEM {operators}",
        "{text}",
        True,
        {"provider": "x"},
        structured_output=True,
        vocabulary_path=vocabulary_path,
        max_attempts=1,
        rules_pass={"enabled": False},
        cleanup_candidates=False,
    )
    return seen


def test_generation_node_follows_the_vocabulary_switch(monkeypatch, vocab_on):
    off = _generation_call(monkeypatch, None)
    on = _generation_call(monkeypatch, vocab_on)

    def props(seen: dict) -> dict:
        return seen["schema"].model_json_schema()["$defs"]["Constraint"]["properties"]

    assert "group" not in props(off) and "group" in props(on)
    # the prompt does not change; the schema carries the guidance
    assert on["system"] == off["system"]
