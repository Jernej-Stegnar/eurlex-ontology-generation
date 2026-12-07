"""Review dashboard (T16 cards, T21 v2 UI): proposal cards for provisions that do not fit the ODRL rule schema.

    uv run streamlit run dashboard/app.py -- --cards-dir <P2 output folder>

(or set NONFIT_CARDS_DIR). Reads cards.json, cases.jsonl and rules.json from that folder; every click
appends one line to decisions.jsonl there (append-only; the card's state is replayed from it).

Two screens: Review (one card: name and definition editable in place, one expander per case with Accept /
Reject, the card decision) and Merge (rank candidate targets by three criteria, see the records a merge moves).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eurlex_ontology_generation.nonfit.decisions import DecisionError, append, make_decision  # noqa: E402
from eurlex_ontology_generation.nonfit.review import (  # noqa: E402
    MAPPING_LABEL, VERDICT_ICON, badges, case_rows, counts, decision_summary, duplicate_check, load_bundle,
    merge_candidates, merge_effect, queue)

CATEGORIES = ["exception", "nested_condition", "sanction", "amendment", "validity", "other"]
STATUS_ICON = {"proposed": "⚪", "approved": "🟢", "rejected": "🔴", "merged": "🔀", "one-off": "🟡", "orphaned": "⚫"}


def cards_dir() -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards-dir", default=os.environ.get("NONFIT_CARDS_DIR", "data/08_reporting/nonfit_cards"))
    a, _ = ap.parse_known_args(sys.argv[1:])
    return Path(a.cards_dir)


st.set_page_config(page_title="Non-fit review", layout="wide")
folder = cards_dir()
if not (folder / "cards.json").exists():
    st.error(f"No cards.json in {folder}. Run `python -m eurlex_ontology_generation.nonfit.propose` first.")
    st.stop()
bundle = load_bundle(folder)
states = bundle.states()
merged = bundle.merged(states)
known = {c.card_id for c in bundle.cards}


def open_merge(source: str, target: str = "") -> None:
    """Button callback: switch to the merge screen with a pair preselected."""
    st.session_state.screen = "merge"
    st.session_state.merge_source = source
    if target:
        st.session_state.merge_target = target


def record(card, action: str, **kw) -> bool:
    """Validate and append one decision line; show the error instead of writing on a bad click."""
    s = states[card.card_id]
    try:
        d = make_decision(card, action, who=st.session_state.get("who", ""), version=s.version,
                          known_cards=known, **kw)
    except DecisionError as exc:
        st.error(str(exc))
        return False
    append(bundle.decisions_path, d)
    st.toast(f"Recorded: {action} {card.card_id}" + (f" · {kw.get('case_id')} {kw.get('verdict')}" if action == "case" else ""))
    return True


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Non-fit review")
    st.text_input("Reviewer", value=st.session_state.get("who", "Jernej"), key="who")
    screen = st.radio("Screen", ["review", "merge"], key="screen",
                      format_func={"review": "Review cards", "merge": "Merge cards"}.get, horizontal=True)
    view = st.radio("View", ["queue", "rework", "decided", "all"], key="view",
                    format_func={"queue": "Queue (gate passed, open)", "rework": "Needs rework (gate failed)",
                                 "decided": "Decided", "all": "All cards"}.get)
    cats = st.multiselect("Category", CATEGORIES, default=[])
    st.caption(" · ".join(f"{k}: {v}" for k, v in counts(bundle).items()))
    with st.expander("About this data"):
        st.caption(f"Folder: {folder}")
        st.caption(f"Decisions log: {bundle.decisions_path.name} ({len(bundle.decisions())} lines)")


# ------------------------------------------------------------------ merge screen
def merge_screen() -> None:
    st.subheader("Merge cards")
    st.caption("A merge moves the source card's cases onto the target card as cases to review there. They count "
               "in the catalog only after you accept them on the target. The source card is marked merged; "
               "Reopen on the source undoes it.")
    pool = [c for c in bundle.cards if states[c.card_id].status != "merged"]
    if len(pool) < 2:
        st.info("Fewer than two cards can be merged.")
        return
    ids = [c.card_id for c in pool]
    default_src = st.session_state.get("merge_source") or next(
        (c.card_id for c in pool if c.gate.get("merge_suggestion")), ids[0])
    src_id = st.selectbox("Card to merge away (source)", ids, index=ids.index(default_src) if default_src in ids else 0,
                          format_func=lambda i: f"{i} — {states[i].name or bundle.card(i).name}", key="merge_src_box")
    cands = merge_candidates(bundle, states, src_id)
    st.markdown("**Candidate targets**, ranked by score = text similarity of name + definition + shared mapping "
                "terms + 0.5 × shared acts (each 0–1)")
    st.dataframe(
        [{"target": r["card_id"], "name": r["name"], "text": r["text"], "terms": r["terms"], "acts": r["acts"],
          "score": r["score"], "status": r["status"], "gate suggests": "yes" if r["suggested"] else ""}
         for r in cands[:10]],
        hide_index=True, use_container_width=True)
    tids = [r["card_id"] for r in cands]
    pre = st.session_state.get("merge_target")
    if pre not in tids:
        pre = next((r["card_id"] for r in cands if r["suggested"]), tids[0])
    tgt_id = st.selectbox("Merge into (target)", tids, index=tids.index(pre), key="merge_tgt_box",
                          format_func=lambda i: f"{i} — {states[i].name or bundle.card(i).name}")
    src, tgt = bundle.card(src_id), bundle.card(tgt_id)
    a, b = st.columns(2)
    for col, c, role in ((a, src, "Source"), (b, tgt, "Target")):
        s = states[c.card_id]
        with col:
            st.markdown(f"**{role}: {s.name or c.name}**  \n`{c.card_id}` · {STATUS_ICON.get(s.status, '')} "
                        f"{s.status} · {c.support_acts} acts · {c.support_cases} cases")
            st.markdown(s.definition or c.definition)
            m = c.mapping
            st.caption(f"{MAPPING_LABEL.get(m.get('decision'), m.get('decision'))}: "
                       + ", ".join(f"`{t}`" for t in m.get("terms", [])))
    eff = merge_effect(bundle, states, src_id, tgt_id)
    st.markdown(f"**Records this merge touches:** {len(eff['moving'])} case(s) join `{tgt_id}` as cases to review"
                + (f"; {len(eff['already_on_target'])} already there" if eff["already_on_target"] else "")
                + f". Target status: {eff['target_status']}.")
    if eff["source_status"] == "approved":
        st.warning("The source card is approved; merging it takes its cases out of the catalog until you accept "
                   "them on the target.")
    for r in eff["moving"]:
        with st.expander(f"{r['act']} {r['article']} — {r['quote'][:90]}"):
            st.markdown(f"> {r['quote']}")
            st.markdown(f"[EUR-Lex {r['act']}]({r['link']})")
            for x in r["lines"] + r["weak_lines"]:
                st.caption(f"Extracted now: {x['line']} — {', '.join(x['runs'])}, {x['how']}")
            for g in r["gold_lines"]:
                st.caption(g)
    rename = st.checkbox("Also edit the target's name / definition", key="merge_rename")
    new_name = new_def = None
    if rename:
        new_name = st.text_input("Target name", value=states[tgt_id].name or tgt.name, key=f"mname-{tgt_id}")
        new_def = st.text_area("Target definition", value=states[tgt_id].definition or tgt.definition,
                               key=f"mdef-{tgt_id}", height=90)
    reason = st.text_input("Reason (optional)", key="merge_reason")
    if st.button(f"Merge {src_id} into {tgt_id}", type="primary", key="do_merge"):
        if record(src, "merge", merge_into=tgt_id, reason=reason):
            if rename:
                ts = states[tgt_id]
                record(tgt, "edit", name=new_name, definition=new_def,
                       current_name=ts.name or tgt.name, current_definition=ts.definition or tgt.definition)
            st.session_state.merge_source = ""
            st.rerun()


# ------------------------------------------------------------------ review screen
def review_screen() -> None:
    rows = queue(bundle, view, cats)
    if "card" not in st.session_state or st.session_state.card not in {c.card_id for c, _ in rows}:
        st.session_state.card = rows[0][0].card_id if rows else None
    left, right = st.columns([1, 2.4], gap="large")

    with left:
        st.subheader(f"{len(rows)} cards")
        for c, s in rows:
            label = (f"{STATUS_ICON.get(s.status, '')} {s.name or c.name}  \n"
                     f"{c.support_acts} acts · {c.support_cases} cases · {' · '.join(badges(c)[:2])}")
            if st.button(label, key=f"open-{c.card_id}", use_container_width=True,
                         type="primary" if c.card_id == st.session_state.card else "secondary"):
                st.session_state.card = c.card_id
                st.rerun()

    with right:
        card = bundle.card(st.session_state.card) if st.session_state.card else None
        if card is None:
            st.info("No cards in this view.")
            return
        card_panel(card)


def card_panel(card) -> None:
    cid = card.card_id
    s = states[cid]
    mine = merged.get(cid, [])
    st.caption(f"{cid} · version {s.version} · {STATUS_ICON.get(s.status, '')} **{s.status}** · "
               + " · ".join(badges(card)))
    if s.status in ("rejected", "merged") and (s.reason or s.merge_into):
        st.caption(f"Reason: {s.reason} {('→ merged into ' + s.merge_into) if s.merge_into else ''}")

    # name and definition, editable in place (T21 §2.3)
    saved_name, saved_def = s.name or card.name, s.definition or card.definition
    name = st.text_input("Name", value=saved_name, key=f"name-{cid}-v{s.version}")
    definition = st.text_area("Definition", value=saved_def, key=f"def-{cid}-v{s.version}", height=80)
    changed = (name.strip(), definition.strip()) != (saved_name, saved_def)
    if changed or s.version > 1:
        dups = duplicate_check(bundle, states, cid, name, definition)
        for oid, oname, sim in dups[:3]:
            w1, w2 = st.columns([0.75, 0.25])
            w1.warning(f"Near-duplicate of {oid} '{oname}' (similarity {sim:.2f}, the gate's limit is 0.50).")
            w2.button("Compare in merge screen", key=f"dup-{cid}-{oid}", on_click=open_merge, args=(cid, oid))
    if changed and st.button("Save name / definition", key=f"save-{cid}", type="primary"):
        if record(card, "edit", name=name, definition=definition, current_name=saved_name, current_definition=saved_def):
            st.rerun()

    sugg = card.gate.get("merge_suggestion")
    if sugg and s.status == "proposed":
        st.button(f"The gate suggests merging into {sugg} — open the merge screen", key=f"sugg-{cid}",
                  on_click=open_merge, args=(cid, sugg))

    gate = card.gate or {}
    if not gate.get("passed"):
        with st.expander("❌ Needs rework — automatic checks", expanded=True):
            gate_checks(gate)
    # Jernej 2026-12-07: a focused default view; mapping, reasons, notes, Turtle and checks are one switch away
    technical = st.toggle("Technical details (mapping, Turtle, checks)", key=f"tech-{cid}")
    if technical:
        m = card.mapping
        st.markdown(f"**Mapping: {MAPPING_LABEL.get(m.get('decision'), m.get('decision'))}** — "
                    + ", ".join(f"`{t}`" for t in m.get("terms", []))
                    + (f" ({m.get('relation')})" if m.get("relation") else ""))
        if m.get("reason"):
            st.markdown(f"*Why this mapping:* {m['reason']}")
        if card.note:
            st.info(card.note)
        if card.tbox_ttl and m.get("decision") in ("new", "align"):
            st.markdown("**New declarations this card adds**")
            st.code(card.tbox_ttl, language="turtle")
        st.markdown("**SHACL shape**")
        st.code(card.shape_ttl or "(none)", language="turtle")
        if gate.get("passed"):
            st.markdown("**Automatic checks: ✅ passed**")
            gate_checks(gate)

    # cases (T21 §2.1)
    summ = decision_summary(card, s, mine)
    st.markdown(f"**Cases** — {summ['accepted']} accepted · {summ['rejected']} rejected · "
                f"{summ['unreviewed']} unreviewed"
                + (f" · merged in: {summ['merged_accepted']} accepted, {summ['merged_rejected']} rejected, "
                   f"{summ['merged_open']} to review" if mine else ""))
    rows = case_rows(bundle, card, s, mine)
    first_open = next((r["case_id"] for r in rows if r["verdict"] is None), None)
    for r in rows:
        case_card(card, r, expanded=r["case_id"] == first_open, technical=technical)
    if card.misfits:
        st.markdown("**Cases it does not fit** (the drafter's own list)")
        for mf in card.misfits:
            st.markdown(f"- `{mf.get('case_id')}`: {mf.get('why')}")

    # card decision
    st.divider()
    st.markdown("**Card decision**")
    if summ["stale"]:
        st.warning("The approval on record excludes other cases than the ones now rejected: approve again to apply.")
    st.caption(f"Approve writes: {summ['label']}" if summ["possible"]
               else "All cases are rejected: reject the card or mark it one-off.")
    reason = st.text_input("Reason (required to reject the card)", key=f"reason-{cid}")
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Approve" if summ["action"] == "approve" else "Approve without rejected",
                 type="primary", use_container_width=True, disabled=not summ["possible"], key=f"approve-{cid}"):
        kw = {"cases_out": summ["cases_out"]} if summ["action"] == "approve_partial" else {}
        if record(card, summ["action"], reason=reason, **kw):
            st.rerun()
    if b2.button("Reject card", use_container_width=True, key=f"reject-{cid}"):
        if record(card, "reject", reason=reason):
            st.rerun()
    if b3.button("Mark one-off", use_container_width=True, key=f"oneoff-{cid}"):
        if record(card, "one_off", reason=reason):
            st.rerun()
    if s.status != "proposed" and b4.button("Reopen", use_container_width=True, key=f"reopen-{cid}"):
        if record(card, "reopen", reason=reason):
            st.rerun()
    st.button("Merge this card into another…", key=f"tomerge-{cid}", on_click=open_merge, args=(cid,))

    if s.history:
        with st.expander(f"History ({len(s.history)})"):
            for d in s.history:
                what = (f"case {d.get('case_id')} {d.get('verdict')}" if d["action"] == "case" else d["action"])
                extra = []
                if d.get("cases_out"):
                    extra.append("out: " + ", ".join(d["cases_out"]))
                if d.get("merge_into"):
                    extra.append("into " + d["merge_into"])
                if d.get("edits"):
                    extra.append("; ".join(f"{k} → {v}" for k, v in d["edits"].items()))
                st.caption(f"{d['at']} · {d['who']} · {what} · v{d['card_version']}"
                           + (f" · {d['reason']}" if d.get("reason") else "")
                           + (" · " + " · ".join(extra) if extra else ""))


def gate_checks(gate: dict) -> None:
    for gname, chk in gate.get("checks", {}).items():
        icon = {True: "✅", False: "❌", None: "➖"}[chk["ok"]]
        st.markdown(f"{icon} **{gname}** {chk.get('detail', '')}")


def case_card(card, r: dict, expanded: bool, technical: bool = False) -> None:
    cid, case_id = card.card_id, r["case_id"]
    with st.expander(r["header"], expanded=expanded):
        meta = [f"`{case_id}`"]
        if r["from_card"]:
            meta.append(f"merged in from {r['from_card']}")
        if r["flagged_by"]:
            meta.append(f"flagged by: {r['flagged_by']}")
        meta.append(f"[EUR-Lex {r['act']}]({r['link']})")
        st.caption(" · ".join(meta))
        if r["quote"]:
            st.markdown(f"> {r['quote']}")
        if r["why"]:
            st.caption(f"Why it did not fit: {r['why']}")
        if r["lines"]:
            st.markdown("**What our extractors make of it today**")
            for x in r["lines"]:
                st.markdown(f"- {x['line']}  \n  <small>{', '.join(x['runs'])} · {x['how']}</small>",
                            unsafe_allow_html=True)
        elif r["extracted"] or r["why"].startswith("gold row"):
            pass
        elif r["quote"]:
            st.caption("Extracted now: no rule found for this provision.")
        if r["weak_lines"] and st.checkbox(f"weak matches ({len(r['weak_lines'])})", key=f"weak-{cid}-{case_id}"):
            for x in r["weak_lines"]:
                st.caption(f"{x['line']} — {', '.join(x['runs'])}, {x['how']}")
        for g in r["gold_lines"]:
            st.caption(g)
        for e in (r["examples"] if technical else []):
            st.markdown("**How this card encodes it**" + (f" — {e.get('note')}" if e.get("note") else ""))
            st.code(e.get("turtle", ""), language="turtle")
        if r["verdict"]:
            src = " (from the earlier partial approval)" if r["verdict_source"] == "approve_partial" else ""
            st.caption(f"Verdict: {VERDICT_ICON[r['verdict']]} {r['verdict']}{src}"
                       + (f" — {r['verdict_reason']}" if r["verdict_reason"] else ""))
        c1, c2, c3, c4 = st.columns([0.46, 0.18, 0.18, 0.18])
        why = c1.text_input("Reason (optional)", key=f"cr-{cid}-{case_id}", label_visibility="collapsed",
                            placeholder="Reason (optional)")
        extra = [x for x, _ in merged.get(cid, [])]
        if c2.button("Accept", key=f"acc-{cid}-{case_id}", use_container_width=True):
            if record(card, "case", case_id=case_id, verdict="accept", reason=why, extra_cases=extra):
                st.rerun()
        if c3.button("Reject", key=f"rej-{cid}-{case_id}", use_container_width=True):
            if record(card, "case", case_id=case_id, verdict="reject", reason=why, extra_cases=extra):
                st.rerun()
        if r["verdict_source"] == "case" and c4.button("Clear", key=f"clr-{cid}-{case_id}", use_container_width=True):
            if record(card, "case", case_id=case_id, verdict="clear", extra_cases=extra):
                st.rerun()


if screen == "merge":
    merge_screen()
else:
    review_screen()
