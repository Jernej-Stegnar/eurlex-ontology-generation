"""T25 metric set A: confidence score per case, gates, lower-bound trust, score bands, auto-acceptance + audit,
undo, and the dashboard end to end (AppTest)."""

import csv
import json
import os
from dataclasses import asdict
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from eurlex_ontology_generation.nonfit.cases import Case, write_cases
from eurlex_ontology_generation.nonfit.confidence import (
    cellar_agrees,
    family_line,
    gates,
    overlaps,
    score,
    text_cues,
)
from eurlex_ontology_generation.nonfit.decisions import (
    append,
    make_band_decision,
    make_decision,
    read,
)
from eurlex_ontology_generation.nonfit.review import (
    Bundle,
    agreement,
    auto_accepted,
    auto_candidates,
    band_agreement,
    band_pool,
    band_sample_result,
    human_labels,
    is_audit,
    is_trusted,
    load_bundle,
    lower_bound,
    trusted_bands,
    verdicts_needed,
)
from eurlex_ontology_generation.nonfit.triage import card_key

from .test_nonfit_cards import ACT, make_card

LIVE = Path(
    os.environ.get("NONFIT_LIVE_DIR", r"E:\EurLex\runs\2026-12-01_t16-p2-cards")
)
BACKTEST = Path(r"E:\EurLex\runs\2026-12-09_t25-metrics-backtest\cases.csv")
APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
EIF = "This Regulation shall enter into force on the twentieth day following that of its publication."
NEEDED_CLEAN = 29  # verdicts a band needs, with no rejection, to be trusted (95% lower bound >= 90%)
OLD_RULE_BOUND = 0.61  # lower bound of 9 of 10, which rung 1's old rule trusted
AUDIT_LOW, AUDIT_HIGH = 150, 250  # about 1 in 10 of 2000 ids
HALF = 0.5


def case(
    cid,
    detectors=("text_cue", "condition_cue"),
    category="validity",
    quote=EIF,
    verified=True,
):
    return Case(
        case_id=cid,
        CELEX=ACT,
        quote=quote,
        category=category,
        article="Art. 9",
        detectors=list(detectors),
        verified=verified,
        category_votes={category: 3},
        runs=["pipe15"],
    )


# ------------------------------------------------------------------ score and gates
def test_text_cues_leave_out_reference_sourced_detectors():
    c = case("k1", detectors=("text_cue", "gold-enrichment", "cellar-l2:no-term"))
    assert text_cues(c) == ["text_cue"]
    # one independent detector is not enough
    assert score(c, {})["text"]["agrees"] is False
    assert score(case("k2"), {})["text"]["agrees"] is True


def test_cellar_family_applies_only_to_validity_and_amendment_with_facts():
    anchors = {
        ACT: [{"construct": "validity", "kind": "entry_into_force", "quote": EIF}]
    }
    assert cellar_agrees(case("k1"), anchors) is True
    other = case("k1", quote="Member States may exempt vessels.")
    assert cellar_agrees(other, anchors) is False
    # family does not apply
    assert cellar_agrees(case("k1", category="exception"), anchors) is None
    assert cellar_agrees(case("k1"), {}) is None  # no facts for the act
    # wrong construct
    assert cellar_agrees(case("k1", category="amendment"), anchors) is False
    assert overlaps("shall enter into force on the twentieth day", EIF)
    sc = score(case("k1"), anchors)
    assert (sc["score"], sc["band"]) == (2, "s2") and "Cellar agrees" in family_line(sc)
    assert score(case("k1", detectors=("text_cue",)), {})["band"] == "s0"


def test_gates_keep_unsafe_cases_out_of_any_band():
    card = make_card(case_ids=["k1"], gate={"passed": True})
    assert gates(case("k1"), card, "proposed") == []
    assert "quote not verified" in gates(case("k1", verified=False), card, "proposed")
    assert "card failed the automatic check" in gates(
        case("k1"), make_card(gate={"passed": False}), "proposed"
    )
    assert "case category differs from the card's" in gates(
        case("k1", category="exception"), card, "proposed"
    )
    assert "card is merged" in gates(case("k1"), card, "merged")
    assert gates(None, card, "proposed") == ["no case record"]


# ------------------------------------------------------------------ trust rule
def test_lower_bound_rule_needs_29_clean_verdicts():
    assert (verdicts_needed(0), verdicts_needed(1), verdicts_needed(2)) == (29, 46, 61)
    assert is_trusted(29, 29) and not is_trusted(28, 28)
    assert is_trusted(45, 46) and not is_trusted(44, 45)
    assert not is_trusted(9, 10) and round(lower_bound(9, 10), 2) == OLD_RULE_BOUND
    assert lower_bound(0, 0) == 0.0 and not is_trusted(0, 0)


def test_is_audit_is_stable_and_about_one_in_ten():
    ids = [f"case{i}" for i in range(2000)]
    picks = [is_audit(i) for i in ids]
    assert picks == [is_audit(i) for i in ids]
    assert AUDIT_LOW < sum(picks) < AUDIT_HIGH


# ------------------------------------------------------------------ bands on a bundle
def _bundle(tmp_path, n=40, accepted=29, rejected=0):
    ids = [f"k{i}" for i in range(n)]
    card = make_card(case_ids=ids, gate={"passed": True})
    b = Bundle(folder=tmp_path, cards=[card], cases={i: case(i) for i in ids})
    for i in ids[:accepted]:
        append(
            b.decisions_path,
            make_decision(card, "case", who="J", case_id=i, verdict="accept"),
        )
    for i in ids[accepted : accepted + rejected]:
        append(
            b.decisions_path,
            make_decision(card, "case", who="J", case_id=i, verdict="reject"),
        )
    return b, card, ids


def test_band_earns_trust_and_offers_the_rest_minus_audits(tmp_path):
    b, card, ids = _bundle(tmp_path)
    agr = band_agreement(b, {})
    assert agr["s1"]["agree"] == NEEDED_CLEAN and trusted_bands(agr) == {"s1"}
    auto, audit = auto_candidates(b, {}, {"s1"})
    rest = ids[29:]
    assert sorted(k for _, k, _ in auto + audit) == sorted(rest)
    assert all(is_audit(k) for _, k, _ in audit) and not any(
        is_audit(k) for _, k, _ in auto
    )
    assert len(band_pool(b, "s1", {})) == len(rest)


def test_band_not_trusted_with_one_rejection_in_30(tmp_path):
    b, _, _ = _bundle(tmp_path, accepted=29, rejected=1)
    assert trusted_bands(band_agreement(b, {})) == set()


def test_auto_and_group_lines_are_not_labels_audit_and_sample_are(tmp_path):
    b, card, ids = _bundle(tmp_path, n=6, accepted=0)
    append(
        b.decisions_path,
        make_band_decision(
            card,
            "case",
            who="auto",
            case_id="k0",
            verdict="accept",
            via="auto",
            band="s1",
        ),
    )
    append(
        b.decisions_path,
        make_decision(
            card, "case", who="J", case_id="k1", verdict="accept", via="group"
        ),
    )
    append(
        b.decisions_path,
        make_band_decision(
            card,
            "case",
            who="J",
            case_id="k2",
            verdict="reject",
            via="audit",
            band="s1",
        ),
    )
    append(
        b.decisions_path,
        make_decision(
            card, "case", who="J", case_id="k3", verdict="accept", via="sample"
        ),
    )
    assert sorted((d["case_id"], d["source"]) for d in human_labels(b)) == [
        ("k2", "audit"),
        ("k3", "sample"),
    ]
    assert band_agreement(b, {})["s1"] == {
        "agree": 1,
        "disagree": 1,
        "by_category": {"validity": {"agree": 1, "disagree": 1}},
    }
    assert auto_accepted(b) == [(card.card_id, "k0", "s1")]
    assert read(b.decisions_path)[0]["band"] == "s1"


def test_implicit_accepts_of_approved_cards_do_not_earn_tier_trust(tmp_path):
    b, card, ids = _bundle(tmp_path, n=3, accepted=0)
    b.triage = {
        card.card_id: {
            "key": card_key(card, card.case_ids),
            "verdict": {
                "approve": True,
                "sure": "high",
                "cases": [{"case_id": i, "fits": True, "sure": "high"} for i in ids],
            },
        }
    }
    append(b.decisions_path, make_decision(card, "approve", who="J"))
    a = agreement(b)
    assert a["tiers"]["sure_fit"] == {"agree": 0, "disagree": 0}
    assert a["by_source"]["approved card"] == {"agree": 3, "disagree": 0}


def test_band_sample_result_counts_rejections_as_band_errors(tmp_path):
    b, card, _ = _bundle(tmp_path, n=4, accepted=0)
    append(
        b.decisions_path,
        make_decision(
            card, "case", who="J", case_id="k0", verdict="accept", via="sample"
        ),
    )
    append(
        b.decisions_path,
        make_decision(
            card, "case", who="J", case_id="k1", verdict="reject", via="sample"
        ),
    )
    r = band_sample_result(
        [(card.card_id, "k0"), (card.card_id, "k1"), (card.card_id, "k2")], b.states()
    )
    assert (r["size"], r["checked"], r["wrong"]) == (3, 2, 1) and r["lower"] < HALF


# ------------------------------------------------------------------ live data (read only)
@pytest.mark.skipif(
    not (LIVE / "cards.json").exists() or not BACKTEST.exists(),
    reason="live folder not on this machine",
)
def test_live_text_family_reproduces_the_backtest_split():
    b = load_bundle(LIVE)
    labels = {
        r["case_id"]: r["label"] == "True"
        for r in csv.DictReader(open(BACKTEST, encoding="utf-8"))
    }
    cells = {True: [0, 0], False: [0, 0]}
    for cid, lab in labels.items():
        agrees = score(b.cases[cid], {})["text"]["agrees"]
        cells[agrees][0] += lab
        cells[agrees][1] += 1
    assert cells == {True: [25, 28], False: [14, 28]}


# ------------------------------------------------------------------ the app end to end
def _app_folder(tmp_path, accepted=29):
    ids = [f"k{i}" for i in range(36)]
    card = make_card(
        card_id="S-validity", origin="seed", case_ids=ids, gate={"passed": True}
    )
    (tmp_path / "cards.json").write_text(json.dumps([asdict(card)]), encoding="utf-8")
    write_cases([case(i) for i in ids], tmp_path / "cases.jsonl")
    for i in ids[:accepted]:
        append(
            tmp_path / "decisions.jsonl",
            make_decision(card, "case", who="J", case_id=i, verdict="accept"),
        )
    return tmp_path, card, ids


def _app(folder):
    os.environ["NONFIT_CARDS_DIR"] = str(folder)
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def test_app_auto_accepts_a_trusted_band_then_undo_pauses_it(tmp_path):
    folder, card, ids = _app_folder(tmp_path)
    at = _app(folder)
    lines = read(folder / "decisions.jsonl")
    auto = [d for d in lines if d.get("via") == "auto"]
    rest = ids[29:]
    assert sorted(d["case_id"] for d in auto) == sorted(
        k for k in rest if not is_audit(k)
    )
    assert all(
        d["who"] == "auto" and d["band"] == "s1" and "lower bound" in d["reason"]
        for d in auto
    )
    at.run()  # a second load writes nothing new
    assert len(read(folder / "decisions.jsonl")) == len(lines)
    next(b for b in at.button if b.key == "auto_undo").click().run()
    assert not at.exception and (folder / "auto_off").exists()
    assert auto_accepted(load_bundle(folder)) == []
    at.run()  # paused: nothing re-accepted
    assert auto_accepted(load_bundle(folder)) == []
    for screen in ("insights", "calibrate"):
        at.radio(key="screen").set_value(screen).run()
        assert not at.exception, at.exception


def test_app_writes_nothing_automatic_without_a_trusted_band(tmp_path):
    folder, _, _ = _app_folder(tmp_path, accepted=28)
    _app(folder)
    assert not [d for d in read(folder / "decisions.jsonl") if d.get("via") == "auto"]
