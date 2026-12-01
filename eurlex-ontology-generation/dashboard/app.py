"""T16 review dashboard: proposal cards for provisions that do not fit the ODRL rule schema.

    uv run streamlit run dashboard/app.py -- --cards-dir <P2 output folder>

(or set NONFIT_CARDS_DIR). Reads cards.json, cases.jsonl and rules.json from that folder; every click
appends one line to decisions.jsonl there (append-only; the card's state is replayed from it).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eurlex_ontology_generation.nonfit.decisions import DecisionError, append, make_decision  # noqa: E402
from eurlex_ontology_generation.nonfit.review import badges, case_rows, counts, load_bundle, queue  # noqa: E402

CATEGORIES = ["exception", "nested_condition", "sanction", "amendment", "validity", "other"]
STATUS_ICON = {"proposed": "⚪", "approved": "🟢", "rejected": "🔴", "merged": "🔀", "one-off": "🟡", "orphaned": "⚫"}


def cards_dir() -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards-dir", default=os.environ.get("NONFIT_CARDS_DIR", "data/08_reporting/nonfit_cards"))
    a, _ = ap.parse_known_args(sys.argv[1:])
    return Path(a.cards_dir)


st.set_page_config(page_title="T16 non-fit review", layout="wide")
folder = cards_dir()
if not (folder / "cards.json").exists():
    st.error(f"No cards.json in {folder}. Run `python -m eurlex_ontology_generation.nonfit.propose` first.")
    st.stop()
bundle = load_bundle(folder)
states = bundle.states()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("T16 review")
    who = st.text_input("Reviewer", value=st.session_state.get("who", "Jernej"), key="who")
    view = st.radio("View", ["queue", "rework", "decided", "all"],
                    format_func={"queue": "Queue (gate passed, open)", "rework": "Needs rework (gate failed)",
                                 "decided": "Decided", "all": "All cards"}.get)
    cats = st.multiselect("Category", CATEGORIES, default=[])
    st.caption(" · ".join(f"{k}: {v}" for k, v in counts(bundle).items()))
    st.caption(f"Folder: {folder}")
    st.caption(f"Decisions log: {bundle.decisions_path.name} ({len(bundle.decisions())} lines)")

rows = queue(bundle, view, cats)
if "card" not in st.session_state or st.session_state.card not in {c.card_id for c, _ in rows}:
    st.session_state.card = rows[0][0].card_id if rows else None

left, right = st.columns([1, 2.4], gap="large")

# ------------------------------------------------------------------ queue
with left:
    st.subheader(f"{len(rows)} cards")
    for c, s in rows:
        label = (f"{STATUS_ICON.get(s.status, '')} {s.name or c.name}  \n"
                 f"{c.support_acts} acts · {c.support_cases} cases · {' · '.join(badges(c))}")
        if st.button(label, key=f"open-{c.card_id}", use_container_width=True,
                     type="primary" if c.card_id == st.session_state.card else "secondary"):
            st.session_state.card = c.card_id
            st.rerun()

# ------------------------------------------------------------------ card
with right:
    card = bundle.card(st.session_state.card) if st.session_state.card else None
    if card is None:
        st.info("No cards in this view.")
        st.stop()
    s = states[card.card_id]
    st.subheader(f"{s.name or card.name}")
    st.caption(f"{card.card_id} · version {s.version} · status **{s.status}** · " + " · ".join(badges(card)))
    if s.status in ("rejected", "merged") and (s.reason or s.merge_into):
        st.caption(f"Reason: {s.reason} {('→ ' + s.merge_into) if s.merge_into else ''}")
    st.markdown(f"**Definition.** {s.definition or card.definition}")
    m = card.mapping
    st.markdown(f"**Mapping: {m.get('decision')}** — {', '.join(f'`{t}`' for t in m.get('terms', []))}"
                + (f" ({m.get('relation')})" if m.get("relation") else ""))
    st.markdown(f"*Why:* {m.get('reason', '')}")
    if card.note:
        st.info(card.note)

    gate = card.gate or {}
    with st.expander(("✅ Gate passed" if gate.get("passed") else "❌ Needs rework") + " — checks", expanded=not gate.get("passed")):
        for name, chk in gate.get("checks", {}).items():
            icon = {True: "✅", False: "❌", None: "➖"}[chk["ok"]]
            st.markdown(f"{icon} **{name}** {chk.get('detail', '')}")

    t1, t2, t3 = st.tabs(["Cases", "Turtle + shape", "Examples and misfits"])
    with t1:
        st.caption("Tick cases to exclude them, then use 'Approve, excluding ticked'.")
        excluded = []
        for r in case_rows(bundle, card):
            box, body = st.columns([0.06, 0.94])
            if box.checkbox("x", key=f"ex-{card.card_id}-{r['case_id']}", label_visibility="collapsed",
                            value=r["case_id"] in s.cases_out):
                excluded.append(r["case_id"])
            with body:
                st.markdown(f"**[{r['act']}]({r['link']})** {r['article']} · `{r['case_id']}`"
                            + (f" · {r.get('detectors', '')}" if r.get("detectors") else ""))
                if r["quote"]:
                    st.markdown(f"> {r['quote']}")
                if r["why"]:
                    st.caption(f"Why it did not fit: {r['why']}")
                for e in r["extracted"]:
                    st.caption(f"Extracted now ({e['run']}, {e['how']}): {e['kind']} " + json.dumps(e["rule"], ensure_ascii=False))
                for g in r["gold"]:
                    st.caption(f"Gold {g['gold_id']}: {g['rule_type']} · {g['assignee']} · {g['action']} · "
                               f"{g['target']} · constraints: {g['constraints'] or '-'} · flags: {g['flags'] or '-'}")
                if not r["extracted"] and r["quote"] and not r["why"].startswith("gold row"):
                    st.caption("Extracted now: no rule found for this provision.")
    with t2:
        st.markdown("**Declarations (tbox)**" + (" — none: reuses existing terms" if not card.tbox_ttl else ""))
        if card.tbox_ttl:
            st.code(card.tbox_ttl, language="turtle")
        st.markdown("**SHACL shape**")
        st.code(card.shape_ttl or "(none)", language="turtle")
    with t3:
        for i, e in enumerate(card.examples, 1):
            st.markdown(f"**Example {i}** — case `{e.get('case_id')}`. {e.get('note', '')}")
            st.code(e.get("turtle", ""), language="turtle")
        st.markdown("**Cases it does not fit**")
        for mf in card.misfits or []:
            st.markdown(f"- `{mf.get('case_id')}`: {mf.get('why')}")
        if not card.misfits:
            st.caption("None given.")

    # -------------------------------------------------------------- actions
    st.divider()
    st.markdown("**Decision**")
    reason = st.text_input("Reason (required to reject; optional otherwise)", key=f"reason-{card.card_id}")
    others = [c.card_id for c in bundle.cards if c.card_id != card.card_id]

    def decide(action: str, **kw) -> None:
        try:
            d = make_decision(card, action, who=who, reason=reason, version=s.version,
                              known_cards={c.card_id for c in bundle.cards}, **kw)
        except DecisionError as exc:
            st.error(str(exc))
            return
        append(bundle.decisions_path, d)
        st.toast(f"Recorded: {action} {card.card_id}")
        st.rerun()

    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Approve", type="primary", use_container_width=True):
        decide("approve")
    if b2.button(f"Approve, excluding {len(excluded)} ticked", use_container_width=True):
        decide("approve_partial", cases_out=excluded)
    if b3.button("Reject", use_container_width=True):
        decide("reject")
    if b4.button("Mark one-off", use_container_width=True):
        decide("one_off")
    c1, c2 = st.columns(2)
    with c1.form(f"edit-{card.card_id}"):
        new_name = st.text_input("Name", value=s.name or card.name)
        new_def = st.text_area("Definition", value=s.definition or card.definition, height=100)
        if st.form_submit_button("Save edit"):
            decide("edit", name=new_name, definition=new_def)
    with c2.form(f"merge-{card.card_id}"):
        default = others.index(card.gate["merge_suggestion"]) if card.gate.get("merge_suggestion") in others else 0
        target = st.selectbox("Merge this card's cases into", others, index=default if others else None)
        if st.form_submit_button("Merge"):
            decide("merge", merge_into=target or "")
    if s.status != "proposed" and st.button("Reopen (back to proposed)"):
        decide("reopen")

    if s.history:
        with st.expander(f"History ({len(s.history)})"):
            for d in s.history:
                st.caption(f"{d['at']} · {d['who']} · {d['action']} · v{d['card_version']} · {d['reason']} "
                           f"{'· out: ' + ', '.join(d['cases_out']) if d['cases_out'] else ''}"
                           f"{'· into ' + d['merge_into'] if d['merge_into'] else ''}"
                           f"{'· ' + json.dumps(d['edits'], ensure_ascii=False) if d['edits'] else ''}")
