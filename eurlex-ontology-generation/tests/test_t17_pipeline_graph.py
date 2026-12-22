"""T17 item 4: the pipeline-built candidate graph and its check (ontology_build.pipeline_graph, graph_check)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rdflib import Graph, Literal
from rdflib.namespace import RDF, RDFS

from eurlex_ontology_generation.ontology_build import graph_check as GC
from eurlex_ontology_generation.ontology_build import pipeline_graph as PG
from eurlex_ontology_generation.ontology_build.schema import schema_graph
from eurlex_ontology_generation.postpass.common import Chunk
from eurlex_ontology_generation.utils.rdf_export import ODRL, namespaces

EO = namespaces()["eo"]
CELEX = "32099R0001"
EXIT_CANNOT_RUN = 2
KEPT_RULES, RULES_IN_RUN, QUOTE_DROPS, DROP_SHARE = 2, 4, 2, 0.5
TEXT = (
    "Article 1\nThe Authority shall publish the annual report on its website.\n"
    "Article 2\nMember States may request the data from the Authority.\n"
    "Article 3\nThis Regulation shall enter into force on 1 January 2020.\n"
)
CLASSES = [
    {"name": "Authority", "type": "Party", "is_a": "EUBody", "kind": "individual"},
    {"name": "MemberState", "type": "Party", "is_a": "Country", "kind": "class"},
    {"name": "AnnualReport", "type": "Asset", "is_a": "Document", "kind": "class"},
    {"name": "Website", "type": "Asset", "is_a": "Resource", "kind": "class"},
]


def _rule(
    party: str, action: str, evidence: str | None, asset: str = "AnnualReport"
) -> dict:
    return {
        "action": action,
        "action_label": action,
        "action_object": "the annual report",
        "party": party,
        "asset": asset,
        "constraints": [
            {
                "left_operand": "condition",
                "operator": "eq",
                "right_operand": "on its website",
                "unit": "",
            }
        ],
        "provision": "article",
        "evidence": evidence,
    }


def _chunk(duties: list[dict], permissions: list[dict] | None = None) -> Chunk:
    onto = {
        "classes": CLASSES,
        "relationships": [
            {"source": "Authority", "relation": "owns", "target": "Website"}
        ],
        "rights_model": {
            "permissions": permissions or [],
            "prohibitions": [],
            "duties": duties,
        },
    }
    return Chunk(f"{CELEX}_0", CELEX, TEXT, onto, "revision")


@pytest.fixture
def world(tmp_path: Path) -> dict:
    gold = tmp_path / "gold"
    (gold / "source").mkdir(parents=True)
    (gold / "source" / f"{CELEX}.txt").write_text(TEXT, encoding="utf-8")
    (gold / f"{CELEX}.csv").write_text(
        "gold_id,rule_type\n32099R0001-001,duty\n32099R0001-002,permission\n32099R0001-003,none\n",
        encoding="utf-8",
    )
    accepted = tmp_path / "accepted"
    accepted.mkdir()
    schema_graph().serialize(accepted / "l0_schema.ttl", format="turtle")
    verdicts = tmp_path / "chunk_judged.csv"
    verdicts.write_text(
        "CELEX,rid,j_gold_id,j_cls\n"
        f"{CELEX},{CELEX}_0#0,32099R0001-002,correct\n"
        f"{CELEX},{CELEX}_0#1,32099R0001-001,correct\n"
        f"{CELEX},{CELEX}_0#2,32099R0001-001,correct\n",
        encoding="utf-8",
    )
    return {
        "sources": [gold / "source"],
        "accepted": accepted,
        "verdicts": verdicts,
        "out": tmp_path / "build",
    }


def _build(world: dict, chunk: Chunk) -> dict:
    return PG.write_build(
        [chunk],
        world["out"],
        world["sources"],
        verdicts=world["verdicts"],
        accepted=world["accepted"],
        about={"run": "test"},
    )


def _good_chunk() -> Chunk:
    return _chunk(
        duties=[
            _rule(
                "Authority",
                "publish",
                "The Authority shall publish the annual report on its website.",
            ),  # kept
            _rule("Authority", "publish", None),  # no quote
            _rule(
                "Authority",
                "publish",
                "The Authority shall publish the report every week.",
            ),  # not in the act
        ],
        permissions=[
            _rule(
                "MemberState",
                "request",
                "Member States may request the data from the Authority.",
            )
        ],
    )


def _check(world: dict, reasoner: bool = False) -> int:
    argv = ["--build", str(world["out"]), "--sources", *map(str, world["sources"])]
    return GC.main(argv + ([] if reasoner else ["--no-reasoner"]))


# ---------------------------------------------------------------------------------------------- builder
def test_builder_keeps_only_rules_with_a_verbatim_quote(world):
    m = _build(world, _good_chunk())
    g = Graph().parse(world["out"] / f"{CELEX}.ttl")
    rules = set(g.subjects(RDF.type, ODRL.Duty)) | set(
        g.subjects(RDF.type, ODRL.Permission)
    )
    assert len(rules) == KEPT_RULES
    for node in rules:
        assert g.value(node, EO.status) == Literal("candidate")
        assert g.value(node, EO.source) == Literal("pipeline")
        assert str(g.value(node, EO.quote)) in TEXT
        assert g.value(node, ODRL.assignee) is not None
    why = sorted(d["why"] for d in m["dropped"])
    assert why == ["no quote", "quote not found in the act text"]
    # rule ids count in the scorer's order: permissions first, then duties
    assert {k["rid"] for k in m["kept"]} == {f"{CELEX}_0#0", f"{CELEX}_0#1"}
    # entity links carry no quote, so none is written; they are counted
    assert m["counts"][CELEX]["links_not_written_no_quote"] == 1
    assert all(
        str(o).startswith(str(EO)) for o in g.objects(None, RDFS.subClassOf)
    )  # upper classes only


def test_a_non_party_subject_is_kept_as_text_without_assignee_and_unknown_parties_get_the_role_default(
    world,
):
    chunk = _chunk(
        duties=[
            _rule(
                "Website",
                "publish",
                "The Authority shall publish the annual report on its website.",
            ),  # an Asset
            _rule(
                "Secretariat",
                "publish",
                "The Authority shall publish the annual report on its website.",
            ),  # unknown
        ]
    )
    m = _build(world, chunk)
    assert m["dropped"] == []
    assert m["counts"][CELEX]["assignee_not_written_non_party"] == 1
    g = Graph().parse(world["out"] / f"{CELEX}.ttl")
    sec = PG.PipelineGraphBuilder().ent_iri("Secretariat")
    assert g.value(sec, EO.coreType) == Literal("Party")
    thing = [n for n in g.subjects(EO.assigneeText, Literal("Website"))]
    assert len(thing) == 1 and g.value(thing[0], ODRL.assignee) is None
    # the shapes accept it (warning only), so the check passes
    assert _check(world, reasoner=True) == 0


def test_a_pipeline_rule_with_neither_assignee_nor_subject_text_fails_shacl(world):
    _build(world, _good_chunk())
    ttl = world["out"] / f"{CELEX}.ttl"
    g = Graph().parse(ttl)
    for node in list(g.subjects(EO.source, Literal("pipeline"))):
        if (node, RDF.type, ODRL.Duty) in g:
            g.remove((node, ODRL.assignee, None))
            g.remove((node, EO.assigneeText, None))
    g.serialize(ttl, format="turtle")
    assert _check(world) == 1
    rep = json.loads((world["out"] / GC.REPORT).read_text(encoding="utf-8"))
    assert not rep["checks"]["shacl"]["passed"]


def test_meta_model_names_never_become_entities(world):
    chunk = _chunk(
        duties=[
            _rule(
                "Authority",
                "publish",
                "The Authority shall publish the annual report on its website.",
                asset="Article20Prohibitions",
            )
        ]
    )
    m = _build(world, chunk)
    assert m["counts"][CELEX]["target_not_written_meta_model_name"] == 1


def test_exception_links_become_eo_overrides_between_kept_rules_only(world):
    _build(world, _good_chunk())
    assert (None, EO.overrides, None) not in Graph().parse(
        world["out"] / f"{CELEX}.ttl"
    )
    links = world["out"].parent / "exception_links.csv"
    links.write_text(
        "source,target,relation,how,reason\n"
        f"{CELEX}_0#0,{CELEX}_0#1,overrides,adjudicate,x\n"  # both kept
        f"{CELEX}_0#0,{CELEX}_0#2,overrides,adjudicate,x\n",  # target dropped (no quote)
        encoding="utf-8",
    )
    m = PG.write_build(
        [_good_chunk()],
        world["out"],
        world["sources"],
        verdicts=world["verdicts"],
        accepted=world["accepted"],
        exceptions=links,
    )
    counts = m["counts"][CELEX]
    assert counts["exceptions_written"] == 1
    assert counts["exceptions_not_written_end_not_in_graph"] == 1
    g = Graph().parse(world["out"] / f"{CELEX}.ttl")
    pol = PG.PipelineGraphBuilder().pol
    assert (
        pol[f"pipeline/rule/{CELEX}_0-0"],
        EO.overrides,
        pol[f"pipeline/rule/{CELEX}_0-1"],
    ) in g
    assert (pol[f"pipeline/act/{CELEX}"], ODRL.conflict, EO.priority) in g
    assert _check(world, reasoner=True) == 0


# ------------------------------------------------------------------------------------------ graph_check
def test_graph_check_passes_and_reports(world):
    _build(world, _good_chunk())
    assert _check(world, reasoner=True) == 0
    rep = json.loads((world["out"] / GC.REPORT).read_text(encoding="utf-8"))
    assert rep["passed"] and rep["hermit"]["consistent"] is True
    act = rep["acts"][CELEX]
    assert (
        act["rules_in_run"] == RULES_IN_RUN
        and act["rules_dropped_quote"] == QUOTE_DROPS
    )
    assert act["node_types"]["duties"] == {
        "in_run": 3,
        "in_graph": 1,
        "dropped_missing_or_unfound_quote": 2,
        "dropped_other": {},
    }
    # gold 002 is matched by rule #0 (kept), gold 001 by #1 (kept) and #2 (dropped); 003 is a `none` row
    assert act["gold"] == {
        "gold_rows": 3,
        "gold_rule_rows": 2,
        "rule_rows_matched_by_a_pipeline_rule": 2,
        "rule_rows_matched_by_a_graph_node": 2,
        "rows_matched_by_a_graph_node": 2,
    }
    assert rep["totals"]["rules_dropped_quote_share"] == DROP_SHARE


def test_an_altered_quote_fails(world):
    _build(world, _good_chunk())
    ttl = world["out"] / f"{CELEX}.ttl"
    ttl.write_text(
        ttl.read_text(encoding="utf-8").replace("on its website", "on its own website"),
        encoding="utf-8",
    )
    assert _check(world) == 1
    rep = json.loads((world["out"] / GC.REPORT).read_text(encoding="utf-8"))
    assert not rep["checks"]["quotes_verbatim"]["passed"]


def test_an_unknown_shacl_violation_fails(world):
    _build(world, _good_chunk())
    ttl = world["out"] / f"{CELEX}.ttl"
    g = Graph().parse(ttl)
    node = namespaces()["pol"]["fact/statement/test-1"]
    g.add((node, RDF.type, EO.ValidityStatement))
    g.add((node, EO.validityOf, PG.CELEX[CELEX]))
    g.add((node, EO.validityKind, EO.entryIntoForce))
    g.add(
        (node, EO.validityKind, EO.application)
    )  # two kinds: the extension shapes refuse it
    g.add(
        (
            node,
            EO.quote,
            Literal("This Regulation shall enter into force on 1 January 2020."),
        )
    )
    g.serialize(ttl, format="turtle")
    assert _check(world) == 1
    rep = json.loads((world["out"] / GC.REPORT).read_text(encoding="utf-8"))
    assert (
        not rep["checks"]["shacl"]["passed"]
        and rep["checks"]["quotes_verbatim"]["passed"]
    )


def test_a_changed_accepted_layer_fails(world):
    _build(world, _good_chunk())
    l0 = world["accepted"] / "l0_schema.ttl"
    l0.write_text(l0.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    assert _check(world) == 1
    rep = json.loads((world["out"] / GC.REPORT).read_text(encoding="utf-8"))
    assert not rep["checks"]["accepted_unchanged"]["passed"]


def test_a_new_statement_about_an_accepted_node_fails(world):
    _build(world, _good_chunk())
    ttl = world["out"] / f"{CELEX}.ttl"
    g = Graph().parse(ttl)
    g.add((EO.Party, RDFS.comment, Literal("changed by the pipeline")))
    g.serialize(ttl, format="turtle")
    assert _check(world) == 1
    rep = json.loads((world["out"] / GC.REPORT).read_text(encoding="utf-8"))
    assert not rep["checks"]["no_new_accepted_triples"]["passed"]


APOS_TEXT = (
    "Article 6\nThe Director shall ensure the execution of the Institute’s mission.\n"
)


def test_recover_quote_only_bridges_apostrophes():
    want = "the Institute’s mission"
    assert PG.recover_quote("the Institutes mission", APOS_TEXT) == want
    assert PG.recover_quote("the Institute's mission", APOS_TEXT) == want
    assert PG.recover_quote("the Institute mission", APOS_TEXT) is None  # word changed
    assert PG.recover_quote("Institutes missions", APOS_TEXT) is None  # word changed
    assert PG.recover_quote("stitutes mission", APOS_TEXT) is None  # not a whole word
    assert PG.recover_quote("", APOS_TEXT) is None


def test_a_quote_missing_an_apostrophe_is_kept_with_the_acts_wording(world):
    (world["sources"][0] / f"{CELEX}.txt").write_text(
        TEXT + APOS_TEXT, encoding="utf-8"
    )
    model = "The Director shall ensure the execution of the Institutes mission."
    chunk = _chunk(duties=[_rule("Authority", "ensure", model)])
    m = _build(world, chunk)
    assert m["dropped"] == []
    assert m["counts"][CELEX]["quotes_recovered_apostrophes"] == 1
    g = Graph().parse(world["out"] / f"{CELEX}.ttl")
    quotes = {str(q) for q in g.objects(None, EO.quote)}
    assert (
        "The Director shall ensure the execution of the Institute’s mission" in quotes
    )
    assert _check(world) == 0  # the stored quote is verbatim: the check is unchanged


def test_no_manifest_means_the_check_cannot_run(tmp_path):
    assert (
        GC.main(["--build", str(tmp_path), "--sources", str(tmp_path), "--no-reasoner"])
        == EXIT_CANNOT_RUN
    )
