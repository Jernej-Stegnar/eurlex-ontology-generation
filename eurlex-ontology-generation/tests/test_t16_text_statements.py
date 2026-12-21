"""Statements from the act text (nonfit/text_statements.py; BACKLOG item 23, switch statements.from_text, off)."""

import json
import sys
from pathlib import Path

from eurlex_ontology_generation.nonfit import text_statements as TS
from eurlex_ontology_generation.nonfit import wired_statements as WS
from eurlex_ontology_generation.nonfit.record import norm
from eurlex_ontology_generation.nonfit.scan import read_statements

sys.path.insert(0, str(Path(__file__).parent))
import test_nonfit_statements as T  # noqa: E402

CELEX = "32099R0002"
TEXT = (
    "THE EUROPEAN COMMISSION, Whereas: (1) Regulation (EU) No 1303/2013 should be amended. "
    "HAS ADOPTED THIS REGULATION: "
    "Article 1 Regulation (EU) No 1303/2013 is amended as follows: "
    "(1) in Article 134, the following paragraph is inserted: '1a. Member States shall report.' "
    "(2) in the entries for Turkey, the entry referring to vine leaves is deleted. "
    "Article 2 Annex II to Regulation (EC) No 669/2009 is amended as follows: "
    "(a) the entry referring to dragon fruit is deleted. "
    "Article 3 The approval shall be valid until 30 June 2019. "
    "Article 4 Entry into force This Regulation shall enter into force on the twentieth day following that "
    "of its publication in the Official Journal of the European Union."
)
CHUNKS = [(f"{CELEX}_0", TEXT)]


def _by(stmts, **kw):
    return [s for s in stmts if all(s.get(k) == v for k, v in kw.items())]


def test_act_numbers_become_celex_ids():
    assert TS.celex_of("Regulation (EU) No 1303/2013 is amended") == "32013R1303"
    assert TS.celex_of("Article 26a of Decision 2010/413/CFSP") == "32010D0413"
    assert TS.celex_of("Directive 94/62/EC is amended") == "31994L0062"
    assert TS.celex_of("Regulation (EU) 2016/679 applies") == "32016R0679"
    assert TS.celex_of("Annex III to Directive 2004/37/EC") == "32004L0037"
    assert TS.celex_of("no act here") == ""


def test_one_statement_per_operation_with_the_chapeau_act_and_location():
    st = TS.text_statements(CELEX, CHUNKS, set())
    ins = _by(st, construct="amendment", kind="addition")
    assert (
        len(ins) == 1
        and ins[0]["applies_to"] == "32013R1303"
        and ins[0]["location"] == "Art. 134"
    )
    dels = _by(st, construct="amendment", kind="deletion")
    # the Turkey entry has no article or annex in its own words or its chapeau: not written
    assert [(d["applies_to"], d["location"]) for d in dels] == [
        ("32009R0669", "Annex II")
    ]
    # chapeaus give no statement
    assert not [s for s in st if "amended as follows" in s["quote"]]
    # quotes are verbatim
    assert all(s["source"] == "text" and s["quote"] in TEXT for s in st)


def test_dated_validity_sentences():
    st = TS.text_statements(CELEX, CHUNKS, set())
    end = _by(st, construct="validity", kind="end_of_validity")
    assert [(s["date"], s["applies_to"]) for s in end] == [("2019-06-30", "provision")]
    eif = _by(st, construct="validity", kind="entry_into_force")
    assert (
        len(eif) == 1
        and eif[0]["date"] == ""
        and "twentieth day" in eif[0]["date_expression"]
    )
    # the article heading is cut off
    assert eif[0]["quote"].startswith("This Regulation")
    far = (
        "This Regulation shall apply to "
        + "the operators named in the list of Annex I " * 3
        + "1 May 2099."
    )
    # a date far from its formula is not the formula's date
    assert TS._validity({"text": far}) == []


def test_sentences_a_cellar_statement_holds_get_none():
    taken = {
        norm(
            "This Regulation shall enter into force on the twentieth day following that of its publication"
        )
    }
    st = TS.text_statements(CELEX, CHUNKS, taken)
    assert not _by(st, kind="entry_into_force")


def test_wired_step_appends_text_statements_only_when_switched_on(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *a, **k: (_ for _ in ()).throw(AssertionError)
    )
    run = T._run_dir(tmp_path)
    cache = tmp_path / "cellar"
    cache.mkdir()
    (cache / f"facts_{T.CELEX}.json").write_text(json.dumps(T.FACTS), encoding="utf-8")
    off = WS.run_wired(run, cache, fetch=False)
    cellar = read_statements(run / "statements.jsonl")
    assert "from_text" not in off and {s["source"] for s in cellar} == {"cellar"}
    on = WS.run_wired(run, cache, fetch=False, from_text=True)
    both = read_statements(run / "statements.jsonl")
    # Cellar statements first and unchanged
    assert both[: len(cellar)] == cellar
    assert on["from_text"]["statements"] == len(both) - len(cellar)
    taken = {norm(s["quote"]) for s in cellar}
    assert all(norm(s["quote"]) not in taken for s in both[len(cellar) :])
