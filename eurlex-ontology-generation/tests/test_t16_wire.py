"""T16 statement step wired into sample runs (nonfit/wired_statements.py) and its statements as
RDF candidate nodes (nonfit/statements_rdf.py).

The step only reads the run: its tables stay byte-identical. The RDF nodes must pass SHACL and
HermiT together with a gold graph; tests/fixtures/t16_dev_statements.jsonl holds the 24
statements the step writes for the 12 dev acts (pipeline run 2026-12-03_t18-dev-fix5-claude).
"""

import json
import runpy
import shutil
import sys
from pathlib import Path

import pytest
from rdflib import Graph, Literal
from rdflib.namespace import RDF, XSD

from eurlex_ontology_generation.nonfit import statements_rdf as SR
from eurlex_ontology_generation.nonfit import wired_statements as WS
from eurlex_ontology_generation.nonfit.scan import read_statements
from eurlex_ontology_generation.ontology_build.cellar import check_no_overwrite
from eurlex_ontology_generation.ontology_build.gold import GoldBuilder
from eurlex_ontology_generation.ontology_build.schema import (
    CELEX,
    FD375,
    schema_graph,
    validate,
)
from eurlex_ontology_generation.utils.rdf_export import namespaces

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
import test_nonfit_statements as T  # noqa: E402
import test_ontology_build as G  # noqa: E402

DEV = ROOT / "tests" / "fixtures" / "t16_dev_statements.jsonl"
EO = namespaces()["eo"]
N_VALIDITY, N_AMENDMENT = 14, 10
N_TOY = 5  # statements the step anchors in test_nonfit_statements' toy act
N_LOCATIONS = 3  # one amending instruction for three paragraphs of Art. 152


def _dev() -> list[dict]:
    return read_statements(DEV)


def _gold() -> GoldBuilder:
    b = GoldBuilder()
    b.add_act("32014R0833", G.R0833, G.E0833, G.ACT_TEXT)
    b.add_act("32018R1300", G.R1300, G.E1300, G.ACT_TEXT)
    return b


def _node_of(g: Graph, quote: str):
    return next(g.subjects(EO.quote, Literal(quote)))


# ------------------------------------------------------------------------------ RDF writer
def test_one_candidate_node_per_statement_with_its_quote():
    stmts = _dev()
    g, skipped = SR.statements_graph(stmts)
    assert skipped == []
    validity = set(g.subjects(RDF.type, EO.ValidityStatement))
    amendment = set(g.subjects(RDF.type, EO.Amendment))
    assert (len(validity), len(amendment)) == (N_VALIDITY, N_AMENDMENT)
    for s in stmts:
        node = _node_of(g, s["quote"])  # the quote is kept verbatim
        assert g.value(node, EO.status) == Literal("candidate")
        assert g.value(node, EO.source) == Literal("cellar")
    # the same statements give the same IRIs (stable across runs)
    assert set(SR.statements_graph(stmts)[0].subjects()) == set(g.subjects())


def test_fields_follow_the_quote_and_cellar():
    g, _ = SR.statements_graph(_dev())
    rel = _node_of(
        g, "This Decision shall enter into force on the date of its adoption."
    )
    assert g.value(rel, EO.validityKind) == EO.entryIntoForce
    assert g.value(rel, EO.validityOf) == CELEX["32014D0075"]
    assert g.value(rel, EO.onDate) == Literal("2014-02-10", datatype=XSD.date)
    assert str(g.value(rel, EO.dateExpression)) == "on the date of its adoption"
    app = _node_of(g, "It shall apply from 3 July 2016.")
    assert g.value(app, EO.validityKind) == EO.application
    assert g.value(app, EO.dateExpression) is None
    # the operation is the quote's own formula ("are added"), not Cellar's code C
    add = _node_of(g, "(2) in Article 152, the following paragraphs are added:")
    assert g.value(add, EO.amendmentOperation) == FD375["J"]
    assert g.value(add, EO.amendedAct) == CELEX["32013R1303"]
    assert len(set(g.objects(add, EO.amendedLocation))) == N_LOCATIONS
    rep = _node_of(g, "Joint Action 2001/554/CFSP is hereby repealed.")
    assert g.value(rep, EO.amendmentOperation) == FD375["A"]
    assert g.value(rep, EO.onDate) is None  # Cellar gives no date


def test_statements_the_terms_cannot_hold_are_skipped():
    base = {"CELEX": "32099R0001", "quote": "q", "source": "cellar"}
    val = {**base, "construct": "validity"}
    amd = {**base, "construct": "amendment"}
    bad = [
        {**val, "kind": "transposition", "date": "2099-01-01"},
        {**val, "kind": "application"},  # no date, no wording
        {**amd, "kind": "repeal", "applies_to": "32099R0001"},  # amends itself
        {**amd, "kind": "suspension", "applies_to": "32001F0413"},
        {**base, "construct": "exception", "kind": "defeater"},
        {**val, "quote": "", "kind": "application", "date": "2099-01-01"},
    ]
    g, skipped = SR.statements_graph(bad)
    assert len(skipped) == len(bad) and not set(g.subjects(EO.status, None))


@pytest.mark.skipif(not G.HAS_JAVA, reason="HermiT needs Java")
def test_dev_statements_pass_shacl_and_hermit_with_the_gold_graph():
    gold = _gold()
    stmts, _ = SR.statements_graph(_dev())
    assert check_no_overwrite(gold.accepted + gold.candidates, stmts) == []
    full = schema_graph() + gold.accepted + gold.candidates + stmts
    v = validate(full, reasoner=True)
    assert v["violations"] == 0, v["extension_shapes"]["results"]
    assert v["hermit"]["consistent"] is True


def test_shapes_still_catch_a_broken_candidate():
    g, _ = SR.statements_graph(_dev())
    node = _node_of(g, "It shall apply from 3 July 2016.")
    g.add((node, EO.validityKind, EO.entryIntoForce))  # two kinds
    full = schema_graph() + g
    assert validate(full, reasoner=False)["violations"] >= 1


# ------------------------------------------------------------------------------ the wired step
def _project(tmp_path: Path, enabled: bool) -> Path:
    project = tmp_path / "project"
    shutil.copytree(ROOT / "conf" / "base", project / "conf" / "base")
    (project / "conf" / "local").mkdir()
    if not enabled:
        off = "statements:\n  enabled: false\n  fetch: true\n"
        local = project / "conf" / "local" / "parameters_statements.yml"
        local.write_text(off, encoding="utf-8")
    return project


def _cache(tmp_path: Path) -> Path:
    cache = tmp_path / "cellar"
    cache.mkdir()
    facts = cache / f"facts_{T.CELEX}.json"
    facts.write_text(json.dumps(T.FACTS), encoding="utf-8")
    return cache


@pytest.fixture
def no_network(monkeypatch):
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *a, **k: pytest.fail("network used")
    )


def test_off_writes_nothing(tmp_path, no_network):
    project = _project(tmp_path, False)
    run, cache = T._run_dir(tmp_path), _cache(tmp_path)
    before = T._digest(run)
    args = ["--project", str(project), "--run", str(run), "--facts-dir", str(cache)]
    assert WS.main(args) == 0
    assert T._digest(run) == before


def test_on_writes_side_table_and_rdf_and_leaves_the_rule_tables_identical(
    tmp_path, no_network
):
    project = _project(tmp_path, True)
    run, cache = T._run_dir(tmp_path), _cache(tmp_path)
    tables = T._digest(run / "data")
    args = ["--project", str(project), "--run", str(run), "--facts-dir", str(cache)]
    assert WS.main(args) == 0
    assert T._digest(run / "data") == tables  # rule tables byte-identical
    stmts = read_statements(run / "statements.jsonl")
    assert len(stmts) == N_TOY
    g = Graph().parse(run / "statements.ttl")
    assert len(set(g.subjects(EO.status, Literal("candidate")))) == len(stmts)
    assert {str(q) for q in g.objects(None, EO.quote)} == {s["quote"] for s in stmts}
    for name in ("nonfit_statements.jsonl", "statements_summary.json"):
        assert (run / name).exists()
    # a second call gives the same files
    first = T._digest(run)
    assert WS.main(args) == 0
    assert T._digest(run) == first


def test_api_env_carries_the_switch(tmp_path, monkeypatch):
    project = _project(tmp_path, True)
    monkeypatch.chdir(project)
    argv = ["make_api_env.py", "--env", "api_claude", "--backend", "claude"]
    monkeypatch.setattr(sys, "argv", [*argv, "--model", "claude-sonnet-5-5"])
    runpy.run_path(str(ROOT / "scripts" / "make_api_env.py"), run_name="__main__")
    assert (project / "conf" / "api_claude" / "parameters_statements.yml").is_file()
    assert WS.load_settings(project, "api_claude") == {
        "enabled": True,
        "fetch": True,
        "from_text": False,
    }


def test_driver_runs_the_step_after_repair_and_on_the_archived_run():
    driver = (ROOT / "scripts" / "run_sample.sh").read_text(encoding="utf-8")
    step = driver.index("eurlex_ontology_generation.nonfit.wired_statements")
    assert driver.index("eurlex_ontology_generation.postpass.wired") < step
    assert driver.index("# Archive outputs") < step
    assert '--run "$OUT"' in driver[step : step + 200]
    assert 'CELLAR_CACHE="${CELLAR_CACHE:-$RUNS_DIR/cellar_cache}"' in driver
