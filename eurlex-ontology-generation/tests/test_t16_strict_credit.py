"""m3_credit --strict (BACKLOG item 22): one statement credits one gold row; fields are checked against the gold
row, not against the statement's own quote; spurious statements are counted per source."""

import pandas as pd

from eurlex_ontology_generation.nonfit import m3_credit as M3C
from eurlex_ontology_generation.nonfit import strict_credit as SC
from eurlex_ontology_generation.nonfit.record import norm

APPLY = "It shall apply from 1 October 2018."
LICENCE = "Import licences issued in October 2018 shall be valid from 1 October 2018 until 31 December 2018."


def _row(gid, quote, flags="validity", **kw):
    return {
        "gold_id": gid,
        "CELEX": "A",
        "rule_type": "none",
        "flags": flags,
        "quote": quote,
        "action": kw.get("action", ""),
        "target": kw.get("target", ""),
        "constraints": kw.get("constraints", ""),
        "found": "False",
        "in_input": "True",
    }


def _st(quote, construct="validity", kind="application", source="cellar", **kw):
    return {
        "construct": construct,
        "kind": kind,
        "CELEX": "A",
        "chunk_id": "A_1",
        "quote": quote,
        "nq": norm(quote),
        "source": source,
        "date": kw.get("date", ""),
        "location": kw.get("location", ""),
    }


def test_one_statement_credits_one_row_only():
    gs = pd.DataFrame(
        [
            _row("A-1", APPLY, action="apply"),
            _row("A-2", APPLY + " It shall apply.", action="apply"),
        ]
    )
    st = [_st(APPLY, date="2018-10-01")]
    loose = M3C.credit(gs, st, {}).set_index("gold_id")["credited"]
    strict = SC.credit_strict(gs, st, {}).set_index("gold_id")
    assert loose.sum() == len(gs) and strict["credited"].sum() == 1
    assert "one statement, one row" in " ".join(strict["credit_note"])
    # a second statement lets both rows be credited
    both = SC.credit_strict(
        gs, [*st, _st(APPLY + " It shall apply.", date="2018-10-01")], {}
    )
    assert both["credited"].sum() == len(gs)


def test_fields_are_checked_against_the_gold_row():
    row = _row(
        "A-1",
        LICENCE,
        action="set the period of validity",
        constraints="until 31 December 2018",
    )
    # the statement's own quote passes the wording check, but the gold row has no "apply" and no 2019 date
    assert not SC.fields_agree(_st(LICENCE, date="2018-10-01"), row, {})
    assert SC.fields_agree(
        _st(LICENCE, kind="end_of_validity", date="2018-12-31"), row, {}
    )
    assert not SC.fields_agree(
        _st(LICENCE, kind="end_of_validity", date="2019-12-31"), row, {}
    )
    # a statement whose quote fixes the date by an expression carries no date and is not held to one
    adoption = _row(
        "A-2",
        "This Decision shall enter into force on the date of its adoption.",
        constraints="on the date of its adoption (10 February 2014)",
    )
    assert SC.fields_agree(
        _st(adoption["quote"], kind="entry_into_force"), adoption, {}
    )
    # gold-graph facts decide where they exist
    assert not SC.fields_agree(
        _st(APPLY, date="2018-10-01"),
        _row("A-3", APPLY),
        {"validity_kind": "entryIntoForce"},
    )


def test_amendment_operation_and_location():
    row = _row(
        "A-1",
        "in Article 134, the following paragraph is inserted:",
        flags="amendment",
        action="insert",
        target="paragraph 1a in Article 134 of Regulation (EU) No 1303/2013",
    )
    assert SC.fields_agree(
        _st(row["quote"], "amendment", "addition", location="Art. 134(1a)"), row, {}
    )
    assert SC.fields_agree(
        _st(
            row["quote"], "amendment", "addition", location="Art. 152(5); Art. 134(1a)"
        ),
        row,
        {},
    )
    assert not SC.fields_agree(
        _st(row["quote"], "amendment", "addition", location="Art. 135"), row, {}
    )
    assert not SC.fields_agree(
        _st(row["quote"], "amendment", "repeal", location="Art. 134"), row, {}
    )
    assert SC.location_heads("whole act") == set() and SC.location_heads(
        "Annex II, point 3"
    ) == {"annex ii"}


def test_spurious_statements_are_counted_per_source():
    gs = pd.DataFrame([_row("A-1", APPLY, action="apply")])
    st = [
        _st(APPLY),
        _st(
            "Article 9 is deleted from the act altogether today.",
            "amendment",
            "deletion",
            source="text",
        ),
        {**_st(APPLY), "CELEX": "B"},
    ]
    assert SC.spurious(gs, st) == {
        "cellar": {"statements": 1, "no_gold_row": 0},
        "text": {"statements": 1, "no_gold_row": 1},
    }


def test_cli_strict_mode_reports_spurious_and_default_is_unchanged(
    tmp_path, monkeypatch
):
    gs = pd.DataFrame(
        [
            _row("A-1", APPLY, action="apply"),
            _row("A-2", APPLY + " It shall apply.", action="apply"),
        ]
    )
    status = tmp_path / "r_dev_gold_status.csv"
    gs.to_csv(status, index=False)
    monkeypatch.setattr(
        M3C, "statements_of", lambda run, side=None: [_st(APPLY, date="2018-10-01")]
    )
    out = tmp_path / "o.md"
    assert M3C.main([f"r={status}={tmp_path}", "--out", str(out)]) == 0
    assert "| `none` rows credited by a statement | 2 |" in out.read_text(
        encoding="utf-8"
    )
    assert M3C.main([f"r={status}={tmp_path}", "--strict", "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "strict" in text and "| `none` rows credited by a statement | 1 |" in text
    assert "statements from cellar: overlapping no gold row | 0 of 1" in text
