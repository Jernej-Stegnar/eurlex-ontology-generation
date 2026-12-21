"""T16 statement step (design d): Cellar facts anchored to the act's sentences, written to a side table only."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from eurlex_ontology_generation.nonfit import statements as ST
from eurlex_ontology_generation.nonfit.construct_eval import wording_ok
from eurlex_ontology_generation.nonfit.scan import load_run, read_statements

CELEX = "32099R0001"
N_ANCHORED = 5  # statements the fixture's facts anchor in CHUNKS
N_UNANCHORED = 2  # facts with no sentence to anchor them
N_OWN = 2  # eo_statements the run itself wrote (one per chunk)


def _code(code: str, table: str = "fd_335") -> str:
    return f"{{{code}|http://publications.europa.eu/resource/authority/{table}/{code}}}"


FACTS = {
    "celex": CELEX,
    "work": "http://publications.europa.eu/resource/cellar/x",
    "direct": [{"p": "cdm:resource_legal_replaces_resource_legal", "o": "32001F0413"}],
    "incoming": [],
    "axioms": [
        {
            "src": CELEX,
            "prop": "cdm:resource_legal_date_entry-into-force",
            "tgt": "2099-02-21",
            "ann": {
                "ann:comment_on_date": [
                    f"{_code('DATPUB')} +20 {_code('V')} {_code('ART')} 4"
                ],
                "ann:type_of_date": [_code("EV")],
            },
        },
        {
            "src": CELEX,
            "prop": "cdm:resource_legal_date_entry-into-force",
            "tgt": "2099-06-01",
            "ann": {"ann:type_of_date": [_code("MA")]},
        },
        {
            "src": CELEX,
            "prop": "cdm:resource_legal_amends_resource_legal",
            "tgt": "32010D0413",
            "ann": {
                "ann:reference_to_modified_location": ["{AR|x} 26a"],
                "ann:role2": [_code("R", "fd_375")],
            },
        },
        {
            "src": CELEX,
            "prop": "cdm:resource_legal_repeals_resource_legal",
            "tgt": "32014R0885",
            "ann": {},
        },
        {
            "src": CELEX,
            "prop": "cdm:resource_legal_repeals_resource_legal",
            "tgt": "32006E1002",
            "ann": {},
        },
        {
            "src": CELEX,
            "prop": "cdm:resource_legal_date_end-of-validity",
            "tgt": "2099-12-31",
            "ann": {},
        },
        {
            "src": CELEX,
            "prop": "cdm:directive_date_transposition",
            "tgt": "2100-01-01",
            "ann": {},
        },
    ],
}
# Two overlapping window chunks; headings glued to the first sentence as in the real chunk text.
PREAMBLE = (
    "THE EUROPEAN COMMISSION, Whereas: (1) Decision 2010/413/CFSP should be amended and this Regulation "
    "shall enter into force soon. HAS ADOPTED THIS REGULATION: "
)
BODY1 = (
    "Article 1 Amendment Article 26a of Decision 2010/413/CFSP is replaced by the following: 'Article 26a "
    "Member States shall report.' Article 2 Repeal Implementing Regulation (EU) No 885/2014 is repealed. "
)
BODY2 = (
    "Article 3 Replacement of Framework Decision 2001/413/JHA Framework Decision 2001/413/JHA is replaced with "
    "regard to the Member States bound by this Regulation. Article 4 Entry into force This Regulation shall "
    "enter into force on the twentieth day following that of its publication in the Official Journal of the "
    "European Union. It shall apply from 1 June 2099. Operators shall register by 1 May 2099."
)
CHUNKS = [
    (f"{CELEX}_0", PREAMBLE + BODY1 + BODY2[:60]),
    (f"{CELEX}_1", BODY1[40:] + BODY2),
]


def _by(stmts, construct, **kw):
    return [
        s
        for s in stmts
        if s["construct"] == construct and all(s.get(k) == v for k, v in kw.items())
    ]


def test_anchors_fixed_sentences_with_catalog_fields():
    stmts, nonfit, st = ST.statements_for_act(CELEX, CHUNKS, FACTS, run="t")
    eif = _by(stmts, "validity", kind="entry_into_force")[0]
    # heading cut
    assert eif["quote"].startswith(
        "This Regulation shall enter into force on the twentieth day"
    )
    assert (
        eif["date"] == ""
        and eif["cellar_date"] == "2099-02-21"
        and "twentieth day" in eif["date_expression"]
    )
    app = _by(stmts, "validity", kind="application")[0]
    assert (
        app["quote"] == "It shall apply from 1 June 2099."
        and app["date"] == "2099-06-01"
    )
    rep = _by(stmts, "amendment", applies_to="32010D0413")[0]
    assert (
        rep["kind"] == "replacement"
        and rep["location"] == "Art. 26a"
        and rep["cellar_operation"] == "R"
    )
    assert rep["quote"].startswith("Article 26a of Decision 2010/413/CFSP is replaced")
    rpl = _by(stmts, "amendment", applies_to="32014R0885")[0]
    assert (
        rpl["quote"] == "Implementing Regulation (EU) No 885/2014 is repealed."
        and rpl["kind"] == "repeal"
    )
    # the act-level 'replaces' link
    fd = _by(stmts, "amendment", applies_to="32001F0413")[0]
    assert fd["quote"].startswith(
        "Framework Decision 2001/413/JHA is replaced with regard"
    )
    # every statement is grounded in the chunk text it names and passes the wording check
    texts = dict(CHUNKS)
    assert all(
        s["quote"] in texts[s["chunk_id"]] and s["source"] == "cellar" for s in stmts
    )
    assert all(wording_ok(s) is True for s in stmts)
    # nothing anchored in the preamble, and the preamble's mention is not an anchor
    assert not any("should be amended" in s["quote"] for s in stmts)
    # unanchored facts and facts without an approved term go to the non-fit log, not into statements
    why = {r.text.split(": ", 1)[-1]: r.detector for r in nonfit}
    assert why["repeal of 32006E1002 whole act"] == "cellar-statements:unanchored"
    assert why["end_of_validity 2099-12-31"] == "cellar-statements:unanchored"
    assert any(
        r.detector == "cellar-l2:no-term" and "transposition" in r.text for r in nonfit
    )
    assert st["statements"] == N_ANCHORED and st["unanchored"] == N_UNANCHORED


def test_tie_is_not_an_anchor():
    chunks = [
        (
            f"{CELEX}_0",
            "HAS ADOPTED THIS REGULATION: Article 1 This Regulation shall enter into force on the "
            "day of its adoption. Article 9 This Regulation shall enter into force on the day "
            "following its publication.",
        )
    ]
    facts = {
        "celex": CELEX,
        "direct": [],
        "axioms": [FACTS["axioms"][0] | {"ann": {"ann:type_of_date": [_code("EV")]}}],
    }
    stmts, nonfit, _ = ST.statements_for_act(CELEX, chunks, facts)
    assert stmts == [] and "fit equally well" in nonfit[0].why


def test_other_calendar_date_is_never_an_anchor():
    chunks = [
        (
            f"{CELEX}_0",
            "HAS ADOPTED THIS REGULATION: Article 1 It shall apply from 1 January 2099.",
        )
    ]
    # Cellar says 1 June 2099
    facts = {"celex": CELEX, "direct": [], "axioms": [FACTS["axioms"][1]]}
    stmts, nonfit, _ = ST.statements_for_act(CELEX, chunks, facts)
    assert stmts == [] and nonfit[0].detector == "cellar-statements:unanchored"


def test_act_mention_forms():
    assert ST.act_mention("32010D0413").search("Decision 2010/413/CFSP")
    assert ST.act_mention("32009R0669").search("Regulation (EC) No 669/2009 is")
    assert ST.act_mention("31997R0088").search("Regulation (EC) No 88/97")
    assert ST.act_mention("31994L0062").search("Directive 94/62/EC is amended")
    assert not ST.act_mention("32010D0413").search("Decision 2010/4130")
    assert not ST.act_mention("32009R0669").search("No 1669/2009")


def _run_dir(tmp_path):
    d = tmp_path / "run" / "data" / "04_feature"
    for sub in ("ontology_candidates", "ontology_reviews"):
        (d / sub).mkdir(parents=True)
    onto = {
        "rights_model": {
            "duties": [
                {"action": "report", "action_label": "report", "party": "Member States"}
            ]
        },
        "eo_statements": [{"construct": "exception", "kind": "defeater", "quote": "x"}],
    }
    pd.DataFrame(
        [
            {"chunk_id": cid, "CELEX": CELEX, "ontology": json.dumps(onto)}
            for cid, _ in CHUNKS
        ]
    ).to_csv(d / "ontology_candidates" / "part_001.csv", index=False)
    pd.DataFrame(
        [{"chunk_id": cid, "CELEX": CELEX, "text": t} for cid, t in CHUNKS]
    ).to_csv(d / "ontology_reviews" / "part_001.csv", index=False)
    return tmp_path / "run"


def _digest(folder: Path) -> dict:
    return {
        str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def test_step_leaves_rules_byte_identical_and_writes_side_table(tmp_path, monkeypatch):
    run = _run_dir(tmp_path)
    cache = tmp_path / "cellar"
    cache.mkdir()
    (cache / f"facts_{CELEX}.json").write_text(json.dumps(FACTS), encoding="utf-8")
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *a, **k: pytest.fail("network used")
    )
    before_tables, before = _digest(run / "data"), load_run(str(run))
    out = tmp_path / "out"
    assert ST.main([str(run), "--facts-dir", str(cache), "--out", str(out)]) == 0
    assert _digest(run / "data") == before_tables  # run tables untouched
    side = read_statements(out / "statements.jsonl")
    assert len(side) == N_ANCHORED and (out / "nonfit_statements.jsonl").exists()
    after = load_run(str(run), statements=out / "statements.jsonl")
    for b, a in zip(before.ontology, after.ontology):
        assert a["rights_model"] == b["rights_model"]  # rules identical
        # own statements kept first
        assert a["eo_statements"][: len(b["eo_statements"])] == b["eo_statements"]
    assert sum(len(o["eo_statements"]) for o in after.ontology) == N_OWN + N_ANCHORED
    # default output folder = the run folder; load_run then reads it by itself (and can be told not to)
    assert ST.main([str(run), "--facts-dir", str(cache)]) == 0
    with_side = load_run(str(run)).ontology
    without_side = load_run(str(run), read_side_table=False).ontology
    assert sum(len(o["eo_statements"]) for o in with_side) == N_OWN + N_ANCHORED
    assert sum(len(o["eo_statements"]) for o in without_side) == N_OWN


def test_no_cache_no_fetch_skips_without_network(tmp_path, monkeypatch):
    run = _run_dir(tmp_path)
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *a, **k: pytest.fail("network used")
    )
    s = ST.run_step(str(run), tmp_path / "empty", tmp_path / "out")
    assert s["per_act"][CELEX] == {
        "skipped": "no cached Cellar facts (run with --fetch)"
    }
    assert read_statements(tmp_path / "out" / "statements.jsonl") == []
