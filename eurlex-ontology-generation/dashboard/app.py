"""Review dashboard (T16 cards; T21 interface): proposal cards for provisions that do not fit the ODRL rule schema.

    uv run streamlit run dashboard/app.py -- --cards-dir <P2 output folder>

(or set NONFIT_CARDS_DIR). Reads cards.json, cases.jsonl, rules.json, triage.jsonl and impact.json from that
folder; every click appends one line to decisions.jsonl there (append-only; a card's state is replayed from it).

Four screens (top navigation):
- Review: pick a rule; swipe through the cases you still have to judge (right = fits, left = doesn't fit); then
  decide the rule on its summary. Cases the agent is sure fit, in a group your verdicts have confirmed, are
  pre-accepted and not asked (review.trusted_tiers). Each case shows its score (T25: how many independent signals
  agree, nonfit/confidence.py); low-score cases come first. Cases of a trusted score band are accepted
  automatically (`auto` lines), 1 in 10 still asked as an audit; the sidebar undoes and pauses this.
- Merge: fold a rule into another; candidates ranked by three criteria; the cases that move are listed.
- Calibrate: judge a random sample of one agent group or score band with the same swipe card.
- Insights: your pace, how far the agent and each score band can be trusted, rejection reasons, detector precision.
Trust (T25 set A): the 95% lower bound of agreement with your explicit verdicts ≥ 90% (29 verdicts, none against).
Layout and look: results/research/t21-ui-polish-plan-2026-12-09.md; T25: Claude/results/research/t25-set-a-build-plan-2026-12-10.md.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eurlex_ontology_generation.nonfit.catalog import build_catalog  # noqa: E402
from eurlex_ontology_generation.nonfit.context import article_context  # noqa: E402
from eurlex_ontology_generation.nonfit.decisions import (  # noqa: E402
    REJECT_REASONS, DecisionError, append, is_agent, make_band_decision, make_decision)
from eurlex_ontology_generation.nonfit.impact import effect  # noqa: E402
from eurlex_ontology_generation.nonfit.confidence import family_line, load_anchors  # noqa: E402
from eurlex_ontology_generation.nonfit.review import (  # noqa: E402
    AUDIT_EVERY, MAPPING_LABEL, TIER_LABEL, TRUST_CONFIDENCE, TRUST_TARGET, VERDICT_ICON, agent_cases, agreement,
    auto_accepted, auto_candidates, band_agreement, band_pool, band_sample_result, card_tier, case_band, case_rows,
    counts, decision_summary, draw_sample, duplicate_check, load_bundle, lower_bound, merge_candidates, merge_effect,
    queue, rejections, review_speed, sample_pool, sample_result, trusted_bands, trusted_tiers, verdicts_needed)

CATEGORIES = ["exception", "nested_condition", "sanction", "amendment", "validity", "other"]
CATEGORY_LABEL = {"exception": "Exception", "nested_condition": "Nested condition", "sanction": "Sanction",
                  "amendment": "Amendment", "validity": "Validity", "other": "Other"}
STATUS = {"proposed": ("Open", "slate"), "approved": ("Approved", "green"), "rejected": ("Rejected", "red"),
          "merged": ("Merged", "slate"), "one-off": ("One-off", "amber"), "orphaned": ("Orphaned", "slate")}
GROUP_LABEL = {"needs_you": "Needs your judgement", "merge": "Belongs to an approved rule",
               "agent_approve": "Agent would approve", "agent_reject": "Agent would reject"}
SCREENS = {"review": "Review", "merge": "Merge", "calibrate": "Calibrate", "insights": "Insights"}

CSS = """
<style>
  .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1320px; }
  h1, h2, h3 { letter-spacing: -0.01em; }
  .app-title { font-size: 1.35rem; font-weight: 750; margin: 0; }
  .app-sub { color: #6B7280; font-size: .9rem; margin: 2px 0 0; }
  .rule { background: #fff; border: 1px solid #E6E8F0; border-radius: 18px; padding: 22px 26px;
          box-shadow: 0 1px 2px rgba(16,24,40,.05), 0 8px 24px rgba(16,24,40,.06); margin-bottom: 14px; }
  .rule h2 { font-size: 1.5rem; margin: 8px 0 6px; padding: 0; }
  .rule .def { color: #374151; font-size: 1rem; line-height: 1.55; margin: 0 0 14px; }
  .rule .effect { background: #F5F6FF; border-radius: 12px; padding: 10px 14px; font-size: .9rem; color: #374151; }
  .rule .effect b { color: #1E2433; }
  .rule .agent { margin-top: 10px; font-size: .9rem; color: #374151; }
  .pill { display: inline-block; font-size: .74rem; font-weight: 650; padding: 2px 10px; border-radius: 999px;
          margin-right: 6px; background: #EEF0F6; color: #4B5563; }
  .pill.indigo { background: #EEF0FF; color: #4F46E5; } .pill.green { background: #E8F7EE; color: #15803D; }
  .pill.red { background: #FDECEC; color: #B91C1C; } .pill.amber { background: #FEF3E2; color: #B45309; }
  .strip { display: flex; gap: 18px; flex-wrap: wrap; align-items: center; font-size: .9rem; color: #374151; margin: 4px 0 6px; }
  .strip span::before { content: ""; display: inline-block; width: 9px; height: 9px; border-radius: 50%;
                        margin-right: 6px; vertical-align: 1px; background: #CBD5E1; }
  .strip .todo::before { background: #4F46E5; } .strip .fit::before { background: #16A34A; }
  .strip .misfit::before { background: #DC2626; } .strip .pre::before { background: #86EFAC; }
  .done { background: #fff; border: 1px solid #E6E8F0; border-radius: 16px; padding: 18px 22px; margin: 8px 0 10px; }
  .done h3 { margin: 0 0 4px; font-size: 1.1rem; }
  .muted { color: #6B7280; font-size: .85rem; }
  .group { font-size: .72rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: #6B7280;
           margin: 14px 2px 6px; }
  .st-key-queue button { justify-content: flex-start; text-align: left; background: #fff; border: 1px solid #E6E8F0;
                         border-radius: 12px; padding: 10px 12px; min-height: 0; }
  .st-key-queue button > div, .st-key-queue button span { width: 100%; justify-content: flex-start; }
  .st-key-queue button [data-testid="stMarkdownContainer"] { width: 100%; text-align: left; }
  .st-key-queue button p { text-align: left; font-size: .88rem; line-height: 1.35; color: #4B5563; }
  .st-key-queue button p strong { color: #1E2433; font-weight: 650; }
  .st-key-queue button:hover { border-color: #A5B4FC; }
  .st-key-queue button[kind="primary"] { background: #EEF0FF; border-color: #4F46E5; }
  .st-key-nav [role="radiogroup"] { gap: 2px; background: #E9EBF3; padding: 4px; border-radius: 12px; width: fit-content;
                                    margin-left: auto; }
  .st-key-nav [role="radiogroup"] > div { border-radius: 9px; }
  .st-key-nav [role="radiogroup"] > div[data-selected="true"] { background: #fff; box-shadow: 0 1px 3px rgba(16,24,40,.12); }
  .st-key-nav [data-testid="stRadioOption"] { padding: 6px 18px; margin: 0; cursor: pointer; }
  .st-key-nav [data-testid="stRadioOption"] > div > div:first-child { display: none; }
  .st-key-nav [data-testid="stRadioOption"] p { font-weight: 600; font-size: .9rem; color: #4B5563; }
  .st-key-nav [role="radiogroup"] > div[data-selected="true"] p { color: #1E2433; }
  .tile { background: #fff; border: 1px solid #E6E8F0; border-radius: 14px; padding: 14px 16px; }
  .tile .n { font-size: 1.6rem; font-weight: 750; } .tile .l { color: #6B7280; font-size: .82rem; }
</style>
"""


def args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards-dir", default=os.environ.get("NONFIT_CARDS_DIR", "data/08_reporting/nonfit_cards"))
    ap.add_argument("--source", default=os.environ.get(
        "NONFIT_SOURCE_DIR", str(Path(__file__).resolve().parents[1] / "evaluation" / "gold" / "source")))
    a, _ = ap.parse_known_args(sys.argv[1:])
    return a


st.set_page_config(page_title="Rule review", page_icon="⚖️", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
A = args()
folder = Path(A.cards_dir)
if not (folder / "cards.json").exists():
    st.error(f"No cards.json in {folder}. Run `python -m eurlex_ontology_generation.nonfit.propose` first.")
    st.stop()
bundle = load_bundle(folder)
states = bundle.states()
merged = bundle.merged(states)
known = {c.card_id for c in bundle.cards}
agr = agreement(bundle, states)
trusted = trusted_tiers(agr)
_swipe = components.declare_component("swipe_card", path=str(Path(__file__).resolve().parent / "components" / "swipe_card"))
SAMPLES = folder / "samples.jsonl"       # one line per drawn sample (tier, seed, case ids): what a bulk step relied on
AUTO_OFF = folder / "auto_off"           # T25: present = auto-acceptance paused (undo creates it, resume removes it)
NEED = verdicts_needed(0)                # explicit verdicts a group needs, with no disagreement, to be trusted
QUOTE_PREVIEW = 140                      # characters of a case's quote shown in the compact case list

# T25 metric set A: score bands earn trust from explicit verdicts; a trusted band's unreviewed, gated-in cases are
# accepted with an `auto` line, except 1 in AUDIT_EVERY, which are asked (audit).
anchors = load_anchors(folder)
band_agr = band_agreement(bundle, anchors, states)
trusted_b = trusted_bands(band_agr)
auto_now, audit_now = auto_candidates(bundle, anchors, trusted_b, states)
if auto_now and not AUTO_OFF.exists():
    by_id = {c.card_id: c for c in bundle.cards}
    for card_id, case_id, band in auto_now:
        v = band_agr[band]
        lb = lower_bound(v["agree"], v["agree"] + v["disagree"])
        try:
            append(bundle.decisions_path, make_band_decision(
                by_id[card_id], "case", who="auto", version=states[card_id].version, known_cards=known, case_id=case_id,
                verdict="accept", via="auto", band=band, extra_cases=[x for x, _ in merged.get(card_id, [])],
                reason=f"score band {band} trusted: {v['agree']}/{v['agree'] + v['disagree']} of your verdicts accepted, "
                       f"lower bound {lb:.0%} ({TRUST_CONFIDENCE:.0%})"))
        except DecisionError:
            continue
    st.session_state["auto_written"] = st.session_state.get("auto_written", 0) + len(auto_now)
    states = bundle.states()
    merged = bundle.merged(states)
    auto_now, audit_now = auto_candidates(bundle, anchors, trusted_b, states)
audit_ids = {k for _, k, _ in audit_now}
catalog = build_catalog(bundle.cards, bundle.decisions(), bundle.cases)


# ------------------------------------------------------------------ small helpers
def esc(s) -> str:
    return html.escape(str(s or ""))


def pill(text: str, tone: str = "") -> str:
    return f"<span class='pill {tone}'>{esc(text)}</span>"


def name_of(card) -> str:
    return states[card.card_id].name or card.name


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
    return True


def judge_lists(card) -> tuple[list[dict], list[dict], list[dict]]:
    """(all rows, rows still to judge, rows pre-accepted by a trusted agent group)."""
    rows = case_rows(bundle, card, states[card.card_id], merged.get(card.card_id, []), bundle.agent(card))
    for r in rows:                                   # T25: score, band and gates of each case on this card
        cb = case_band(bundle, card, r["case_id"], states[card.card_id].status, anchors)
        r["band"], r["score"] = cb["band"], cb["score"]
        r["score_line"] = family_line(cb["score"]) if cb["score"] else "no score: " + "; ".join(cb["gates"])
        r["audit"] = r["case_id"] in audit_ids
    pre = [r for r in rows if r["verdict"] is None and r["tier"] == "sure_fit" and "sure_fit" in trusted]
    todo = [r for r in rows if r["verdict"] is None and r not in pre]
    todo.sort(key=lambda r: r["score"]["score"] if r["score"] else -1)       # uncertain (low score) cases first
    return rows, todo, pre


def via_of(r: dict) -> str:
    if is_agent({"who": st.session_state.get("who", "")}):     # an agent reviewing on Jernej's behalf (2026-12-22)
        return "agent"
    return "audit" if r.get("audit") else "click"


def card_payload(card, r: dict, index: int, total: int) -> dict:
    ctx = article_context(A.source, r["act"], r["quote"]) if r["quote"] else None
    ag = r["agent"] or None
    return {"case_id": r["case_id"], "index": index, "total": total, "rule_name": name_of(card),
            "act": r["act"], "article": r["article"], "heading": ctx.heading if ctx else "",
            "before": ctx.before if ctx else "", "match": ctx.match if ctx else "", "after": ctx.after if ctx else "",
            "quote": r["quote"], "link": r["link"], "agent": ag, "reasons": REJECT_REASONS,
            "preselect": (ag or {}).get("reason_code") if ag and not ag.get("fits") else None,
            "extracted": [{"line": x["line"], "source": f"{', '.join(x['runs'])} · {x['how']}"} for x in r["lines"]][:4],
            "gold": r["gold_lines"][:2]}


def apply_deck_action(card, value: dict | None, via: str = "click") -> bool:
    """Write the verdict the swipe card returned, once per nonce. True when something was recorded."""
    if not value or value.get("nonce") == st.session_state.get("deck_nonce"):
        return False
    st.session_state.deck_nonce = value.get("nonce")
    return deck_act(card, value.get("action"), value.get("case_id"), value.get("reason_code"), via)


def deck_act(card, action: str, case_id: str, reason_code: str = "", via: str = "click") -> bool:
    cid = card.card_id
    extra = [x for x, _ in merged.get(cid, [])]
    if action == "fit":
        return record(card, "case", case_id=case_id, verdict="accept", via=via, extra_cases=extra)
    if action == "misfit":
        return record(card, "case", case_id=case_id, verdict="reject", reason_code=reason_code or "other",
                      via=via, extra_cases=extra)
    if action == "skip":
        st.session_state.setdefault("skipped", {}).setdefault(cid, []).append(case_id)
        return True
    if action == "undo":
        last = next((d for d in reversed(states[cid].history) if d["action"] == "case"
                     and d.get("verdict") in ("accept", "reject")
                     and states[cid].case_verdicts.get(d["case_id"]) is d), None)
        if last is None:
            st.toast("Nothing to undo on this rule.")
            return False
        return record(card, "case", case_id=last["case_id"], verdict="clear", extra_cases=extra)
    return False


# ------------------------------------------------------------------ chrome: title, navigation, sidebar
head_l, head_r = st.columns([0.55, 0.45], vertical_alignment="bottom")
with head_l:
    st.markdown("<p class='app-title'>⚖️ Rule review</p><p class='app-sub'>Decide which new ontology terms "
                "encode EU legal provisions well. You judge; the agent pre-sorts.</p>", unsafe_allow_html=True)
with head_r, st.container(key="nav"):
    screen = st.radio("Screen", list(SCREENS), key="screen", format_func=SCREENS.get, horizontal=True,
                      label_visibility="collapsed")

with st.sidebar:
    st.markdown("**Reviewer**")
    st.text_input("Reviewer", value=st.session_state.get("who", "Jernej"), key="who", label_visibility="collapsed")
    view = st.radio("Show", ["queue", "rework", "decided", "all"], key="view",
                    format_func={"queue": "Open rules", "rework": "Failed the automatic check",
                                 "decided": "Decided", "all": "All rules"}.get)
    cats = st.multiselect("Category", CATEGORIES, default=[], format_func=CATEGORY_LABEL.get)
    c = counts(bundle)
    st.markdown(f"<div class='muted'>{c.get('proposed', 0)} open · {c.get('approved', 0)} approved · "
                f"{c.get('rejected', 0)} rejected · {c['cards']} rules in all</div>", unsafe_allow_html=True)
    n_auto = len(auto_accepted(bundle, states))
    if n_auto or AUTO_OFF.exists():
        st.markdown(f"**Accepted automatically: {n_auto}**" + (" · paused" if AUTO_OFF.exists() else ""))
        if n_auto and st.button("Undo automatic acceptances", key="auto_undo", use_container_width=True,
                                help="Clears every automatic acceptance and pauses auto-acceptance."):
            AUTO_OFF.touch()
            by_id = {c.card_id: c for c in bundle.cards}
            for card_id, case_id, _ in auto_accepted(bundle, states):
                append(bundle.decisions_path, make_decision(
                    by_id[card_id], "case", who=st.session_state.get("who", "") or "reviewer", known_cards=known,
                    version=states[card_id].version, case_id=case_id, verdict="clear",
                    extra_cases=[x for x, _ in merged.get(card_id, [])], reason="undo automatic acceptance"))
            st.rerun()
        if AUTO_OFF.exists() and st.button("Resume auto-acceptance", key="auto_resume", use_container_width=True):
            AUTO_OFF.unlink()
            st.rerun()
    with st.expander("About this data"):
        st.caption(f"Folder: {folder}")
        st.caption(f"Decisions log: {bundle.decisions_path.name} ({len(bundle.decisions())} lines)")


# ------------------------------------------------------------------ Review
def group_of(c) -> str:
    if c.gate.get("rework", {}).get("action") == "merge" and not c.gate.get("passed"):
        return "merge"
    return card_tier(c, bundle.agent(c))


def review_screen() -> None:
    rows = queue(bundle, view, cats)
    order = {"needs_you": 0, "merge": 1, "agent_approve": 2, "agent_reject": 3}
    rows.sort(key=lambda cs: order[group_of(cs[0])])                            # stable: keeps the queue order
    if "card" not in st.session_state or st.session_state.card not in {c.card_id for c, _ in rows}:
        st.session_state.card = rows[0][0].card_id if rows else None
    left, right = st.columns([0.29, 0.71], gap="large")

    with left, st.container(key="queue"):
        st.markdown(f"<div class='muted'>{len(rows)} rules</div>", unsafe_allow_html=True)
        groups: dict[str, list] = {}
        for c, s in rows:
            groups.setdefault(group_of(c), []).append((c, s))
        for g in ("needs_you", "merge", "agent_approve", "agent_reject"):
            if not groups.get(g):
                continue
            st.markdown(f"<div class='group'>{GROUP_LABEL[g]} · {len(groups[g])}</div>", unsafe_allow_html=True)
            for c, s in groups[g]:
                _, todo, _ = judge_lists(c)
                sub = (f"{len(todo)} to judge" if todo else "ready to decide") if s.status == "proposed" else STATUS[s.status][0]
                label = f"**{s.name or c.name}**  \n{CATEGORY_LABEL.get(c.category, c.category)} · {c.support_cases} cases · {sub}"
                if st.button(label, key=f"open-{c.card_id}", use_container_width=True,
                             type="primary" if c.card_id == st.session_state.card else "secondary"):
                    st.session_state.card = c.card_id
                    st.session_state.deck = None
                    st.rerun()

    with right:
        card = bundle.card(st.session_state.card) if st.session_state.card else None
        if card is None:
            st.info("Nothing to review in this view.")
            return
        rule_panel(card)


def rule_header(card) -> None:
    s = states[card.card_id]
    status, tone = STATUS.get(s.status, (s.status, ""))
    pills = pill(CATEGORY_LABEL.get(card.category, card.category), "indigo") + pill(status, tone)
    if card.origin == "seed":
        pills += pill("From the LegalRuleML / CDM studies")
    if not card.gate.get("passed"):
        pills += pill("Failed the automatic check", "red")
    eff = effect(card.card_id, card.case_ids, catalog, bundle.impact, bundle.rules)
    effect_txt = f"<b>If you approve:</b> it {esc(eff['what'])}" + (f"; {esc(eff['measured'])}" if eff["measured"] else "") + "."
    agent = bundle.agent(card)
    agent_txt = ""
    if agent:
        verdict = "approve" if agent.get("approve") else "reject"
        tone = "green" if agent.get("approve") else "red"
        if agent.get("sure") != "high":
            tone = "amber"
        agent_txt = (f"<div class='agent'>{pill('Agent would ' + verdict + ('' if agent.get('sure') == 'high' else ' · unsure'), tone)}"
                     f"{esc(agent.get('reason', ''))}</div>")
    rw = card.gate.get("rework", {})
    rework_txt = ""
    if rw.get("action") == "merge":
        rework_txt = (f"<div class='agent'>{pill('Belongs to ' + rw.get('into', ''), 'amber')}{esc(rw.get('reason', ''))}</div>")
    st.markdown(f"<div class='rule'>{pills}<h2>{esc(name_of(card))}</h2>"
                f"<p class='def'>{esc(s.definition or card.definition)}</p>"
                f"<div class='effect'>{effect_txt}</div>{agent_txt}{rework_txt}</div>", unsafe_allow_html=True)


def rule_tools(card) -> None:
    """Secondary actions, kept small: edit, technical details, merge."""
    cid, s = card.card_id, states[card.card_id]
    t1, t2, t3, _ = st.columns([0.16, 0.27, 0.24, 0.33])
    with t1.popover("✎ Edit", use_container_width=True):
        saved_name, saved_def = s.name or card.name, s.definition or card.definition
        name = st.text_input("Name", value=saved_name, key=f"name-{cid}-v{s.version}")
        definition = st.text_area("Definition", value=saved_def, key=f"def-{cid}-v{s.version}", height=110)
        changed = (name.strip(), definition.strip()) != (saved_name, saved_def)
        if changed:
            for oid, oname, sim in duplicate_check(bundle, states, cid, name, definition)[:3]:
                st.warning(f"Close to '{oname}' ({oid}, similarity {sim:.2f}). Consider merging instead.")
            if st.button("Save", key=f"save-{cid}", type="primary"):
                if record(card, "edit", name=name, definition=definition, current_name=saved_name,
                          current_definition=saved_def):
                    st.rerun()
    with t2.popover("Technical details", use_container_width=True):
        m = card.mapping
        st.markdown(f"**Mapping: {MAPPING_LABEL.get(m.get('decision'), m.get('decision'))}** — "
                    + ", ".join(f"`{t}`" for t in m.get("terms", [])) + (f" ({m.get('relation')})" if m.get("relation") else ""))
        if m.get("reason"):
            st.markdown(f"*Why this mapping:* {m['reason']}")
        if card.note:
            st.caption(card.note)
        if card.tbox_ttl and m.get("decision") in ("new", "align"):
            st.markdown("**New declarations**")
            st.code(card.tbox_ttl, language="turtle")
        st.markdown("**SHACL shape**")
        st.code(card.shape_ttl or "(none)", language="turtle")
        st.markdown("**Automatic checks**")
        for gname, chk in card.gate.get("checks", {}).items():
            st.markdown(f"{ {True: '✅', False: '❌', None: '➖'}[chk['ok']] } **{gname}** {chk.get('detail', '')}")
        st.caption(f"{cid} · version {s.version}")
    sugg = card.gate.get("merge_suggestion")
    t3.button(f"⇄ Merge{' into ' + sugg if sugg else '…'}", key=f"tomerge-{cid}", use_container_width=True,
              on_click=open_merge, args=(cid, sugg or ""))


def rule_panel(card) -> None:
    cid, s = card.card_id, states[card.card_id]
    rows, todo, pre = judge_lists(card)
    skipped = st.session_state.get("skipped", {}).get(cid, [])
    queue_now = [r for r in todo if r["case_id"] not in skipped] + [r for r in todo if r["case_id"] in skipped]
    if st.session_state.get("deck") == cid and queue_now:      # judging: a slim header keeps the card in view
        st.markdown(f"<div class='rule' style='padding:14px 22px'>{pill(CATEGORY_LABEL.get(card.category, card.category), 'indigo')}"
                    f"<h2 style='font-size:1.15rem;margin:6px 0 2px'>{esc(name_of(card))}</h2>"
                    f"<div class='muted'>{esc(s.definition or card.definition)}</div></div>", unsafe_allow_html=True)
    else:
        rule_header(card)
        rule_tools(card)
    summ = decision_summary(card, s, merged.get(cid, []), bundle.agent(card), trusted)
    n_fit = sum(1 for r in rows if r["verdict"] == "accept")
    n_mis = sum(1 for r in rows if r["verdict"] == "reject")
    judged_total = len(rows) - len(pre)
    st.markdown(f"<div class='strip'><span class='todo'>{len(todo)} to judge</span><span class='fit'>{n_fit} fit</span>"
                f"<span class='misfit'>{n_mis} don't fit</span>"
                + (f"<span class='pre'>{len(pre)} pre-accepted by the agent</span>" if pre else "") + "</div>",
                unsafe_allow_html=True)
    if judged_total:
        st.progress((judged_total - len(todo)) / judged_total)

    in_deck = st.session_state.get("deck") == cid and queue_now
    if in_deck:
        deck_view(card, queue_now[0], judged_total - len(todo) + 1, judged_total)
        return
    if st.session_state.get("deck") == cid and not queue_now:
        st.session_state.deck = None
        st.toast("All cases judged.")

    if todo and s.status == "proposed":
        if st.button(f"Review {len(todo)} case{'s' if len(todo) != 1 else ''} →", key=f"start-{cid}", type="primary",
                     use_container_width=True):
            st.session_state.deck = cid
            st.rerun()
    decision_panel(card, summ, todo)
    all_cases(card, rows, pre)


def deck_view(card, r: dict, position: int, judged_total: int) -> None:
    """The swipe card for one case of a rule under review, with plain buttons as a fallback."""
    cid = card.card_id
    value = _swipe(card=card_payload(card, r, position, judged_total), key=f"deck-{cid}", default=None)
    if apply_deck_action(card, value, via=via_of(r)):
        st.rerun()
    st.caption(("🔎 Audit: a case of a trusted score band, asked to keep the band honest · " if r["audit"] else "")
               + r["score_line"])
    s1, s2 = st.columns([0.7, 0.3], vertical_alignment="center")
    with s1.expander("Plain buttons (if the card does not respond)"):
        b0, b1, b2, b3 = st.columns(4)
        if b0.button("✕ Doesn't fit", key=f"deck-no-{cid}", use_container_width=True):
            if deck_act(card, "misfit", r["case_id"], (r["agent"] or {}).get("reason_code") or "other", via=via_of(r)):
                st.rerun()
        if b1.button("✓ Fits", key=f"deck-yes-{cid}", use_container_width=True):
            if deck_act(card, "fit", r["case_id"], via=via_of(r)):
                st.rerun()
        if b2.button("Skip", key=f"deck-skip-{cid}", use_container_width=True):
            deck_act(card, "skip", r["case_id"])
            st.rerun()
        if b3.button("↶ Undo", key=f"deck-undo-{cid}", use_container_width=True):
            if deck_act(card, "undo", r["case_id"]):
                st.rerun()
    if s2.button("Stop reviewing", key=f"deck-stop-{cid}", use_container_width=True):
        st.session_state.deck = None
        st.rerun()


def decision_panel(card, summ: dict, todo: list) -> None:
    cid, s = card.card_id, states[card.card_id]
    if s.status != "proposed":
        status, tone = STATUS.get(s.status, (s.status, ""))
        st.markdown(f"<div class='done'>{pill(status, tone)} <span class='muted'>{esc(s.reason)}"
                    f"{(' → ' + esc(s.merge_into)) if s.merge_into else ''}</span></div>", unsafe_allow_html=True)
        if summ["stale_by_agent"]:
            st.info("The agent rejects cases your approval kept; approve again only if you agree.")
        elif summ["stale"]:
            st.warning("Your case verdicts changed since the approval: approve again to apply them.")
    title = "Decide the rule" if not todo else "Or decide the rule now"
    lead = (f"{summ['accepted'] + summ['unreviewed']} cases go in, {summ['rejected']} stay out."
            if summ["possible"] else "Every case is out: reject the rule or mark it one-off.")
    if todo:
        lead += f" The {len(todo)} you haven't judged count as fitting."
    st.markdown(f"<div class='done'><h3>{title}</h3><div class='muted'>{esc(lead)}</div></div>", unsafe_allow_html=True)
    b1, b2, b3, b4 = st.columns([0.34, 0.24, 0.2, 0.22])
    approve_label = "Approve rule" if summ["action"] == "approve" else "Approve without the ones that don't fit"
    if b1.button(approve_label, type="primary", use_container_width=True, disabled=not summ["possible"],
                 key=f"approve-{cid}"):
        kw = {"cases_out": summ["cases_out"]} if summ["action"] == "approve_partial" else {}
        if record(card, summ["action"], **kw):
            st.toast("Rule approved.")
            st.rerun()
    with b2.popover("Reject rule", use_container_width=True):
        reason = st.text_input("Why?", key=f"reason-{cid}")
        if st.button("Reject", key=f"reject-{cid}", type="primary"):
            if record(card, "reject", reason=reason):
                st.rerun()
    if b3.button("One-off", key=f"oneoff-{cid}", use_container_width=True,
                 help="No new term: these cases stay as free-text conditions."):
        if record(card, "one_off"):
            st.rerun()
    if s.status != "proposed" and b4.button("Reopen", key=f"reopen-{cid}", use_container_width=True):
        if record(card, "reopen"):
            st.rerun()


def all_cases(card, rows: list[dict], pre: list[dict]) -> None:
    """Every case as a compact list, for a second look or to change a verdict; and the history."""
    cid = card.card_id
    with st.expander(f"All {len(rows)} cases", expanded=False):
        for r in rows:
            auto = r["verdict_source"] == "case" and states[cid].case_verdicts.get(r["case_id"], {}).get("via") == "auto"
            mark = "🤖" if auto else (VERDICT_ICON[r["verdict"]] if r not in pre else "☑️")
            c1, c2, c3 = st.columns([0.7, 0.15, 0.15], vertical_alignment="center")
            c1.markdown(f"{mark} **{esc((r['act'] + ' ' + r['article']).strip())}** — {esc(r['quote'][:QUOTE_PREVIEW])}"
                        + ("…" if len(r["quote"]) > QUOTE_PREVIEW else "") + f"  \n<span class='muted'>{esc(r['score_line'])}</span>",
                        unsafe_allow_html=True)
            if c2.button("Fits", key=f"acc-{cid}-{r['case_id']}", use_container_width=True):
                if deck_act(card, "fit", r["case_id"], via=via_of(r)):
                    st.rerun()
            if c3.button("Doesn't fit", key=f"rej-{cid}-{r['case_id']}", use_container_width=True):
                if deck_act(card, "misfit", r["case_id"], (r["agent"] or {}).get("reason_code") or "other", via=via_of(r)):
                    st.rerun()
        if pre:
            st.caption("☑️ = pre-accepted: the agent is sure these fit, in a group your own verdicts have confirmed.")
        if any(r["verdict_source"] == "case" and states[cid].case_verdicts.get(r["case_id"], {}).get("via") == "auto"
               for r in rows):
            st.caption("🤖 = accepted automatically: its score band earned trust from your verdicts (Insights).")
    s = states[cid]
    if s.history:
        with st.expander(f"History ({len(s.history)})"):
            for d in reversed(s.history):
                what = (f"case {d.get('case_id')}: {d.get('verdict')}" if d["action"] == "case" else d["action"])
                extra = [x for x in [("out: " + ", ".join(d["cases_out"])) if d.get("cases_out") else "",
                                     ("into " + d["merge_into"]) if d.get("merge_into") else "",
                                     "; ".join(f"{k} → {v}" for k, v in (d.get("edits") or {}).items())] if x]
                st.caption(f"{d['at'][:16].replace('T', ' ')} · {d['who']} · {what}"
                           + (f" · {d['reason']}" if d.get("reason") else "") + (" · " + " · ".join(extra) if extra else ""))


# ------------------------------------------------------------------ Merge
def merge_screen() -> None:
    st.markdown("<div class='rule'><h2>Merge rules</h2><p class='def'>Fold a rule into another one. Its cases move "
                "to the target as cases to judge there, and they count only after you accept them there. Reopen the "
                "source to undo a merge.</p></div>", unsafe_allow_html=True)
    pool = [c for c in bundle.cards if states[c.card_id].status != "merged"]
    if len(pool) < 2:
        st.info("Fewer than two rules can be merged.")
        return
    ids = [c.card_id for c in pool]
    default_src = st.session_state.get("merge_source") or next(
        (c.card_id for c in pool if c.gate.get("merge_suggestion")), ids[0])
    src_id = st.selectbox("Rule to merge away", ids, index=ids.index(default_src) if default_src in ids else 0,
                          format_func=lambda i: f"{states[i].name or bundle.card(i).name}  ({i})", key="merge_src_box")
    cands = merge_candidates(bundle, states, src_id)
    tids = [r["card_id"] for r in cands]
    pre = st.session_state.get("merge_target")
    if pre not in tids:
        pre = next((r["card_id"] for r in cands if r["suggested"]), tids[0])
    tgt_id = st.selectbox("Merge into", tids, index=tids.index(pre), key="merge_tgt_box",
                          format_func=lambda i: f"{states[i].name or bundle.card(i).name}  ({i})")
    with st.expander("Why these candidates? (ranking)"):
        st.caption("Score = similarity of name and definition + shared mapping terms + 0.5 × shared acts (each 0–1).")
        st.dataframe([{"rule": r["name"], "id": r["card_id"], "text": r["text"], "terms": r["terms"], "acts": r["acts"],
                       "score": r["score"], "status": r["status"], "suggested": "yes" if r["suggested"] else ""}
                      for r in cands[:10]], hide_index=True, use_container_width=True)
    src, tgt = bundle.card(src_id), bundle.card(tgt_id)
    a, b = st.columns(2)
    for col, c, role in ((a, src, "Merge away"), (b, tgt, "Into")):
        s = states[c.card_id]
        status, tone = STATUS.get(s.status, (s.status, ""))
        col.markdown(f"<div class='rule'>{pill(role, 'indigo')}{pill(status, tone)}<h2>{esc(s.name or c.name)}</h2>"
                     f"<p class='def'>{esc(s.definition or c.definition)}</p>"
                     f"<div class='muted'>{c.support_acts} acts · {c.support_cases} cases</div></div>", unsafe_allow_html=True)
    eff = merge_effect(bundle, states, src_id, tgt_id)
    st.markdown(f"**{len(eff['moving'])} case(s) move** to “{esc(states[tgt_id].name or tgt.name)}”"
                + (f"; {len(eff['already_on_target'])} are there already" if eff["already_on_target"] else "") + ".")
    if eff["source_status"] == "approved":
        st.warning("The rule you merge away is approved: its cases leave the catalogue until you accept them on the target.")
    for r in eff["moving"]:
        st.markdown(f"<div class='muted'>• <b>{esc((r['act'] + ' ' + r['article']).strip())}</b> — "
                    f"{esc(r['quote'][:160])}</div>", unsafe_allow_html=True)
    rename = st.checkbox("Also edit the target's name or definition", key="merge_rename")
    new_name = new_def = None
    if rename:
        new_name = st.text_input("Target name", value=states[tgt_id].name or tgt.name, key=f"mname-{tgt_id}")
        new_def = st.text_area("Target definition", value=states[tgt_id].definition or tgt.definition,
                               key=f"mdef-{tgt_id}", height=90)
    reason = st.text_input("Note (optional)", key="merge_reason")
    if st.button(f"Merge into “{states[tgt_id].name or tgt.name}”", type="primary", key="do_merge"):
        if record(src, "merge", merge_into=tgt_id, reason=reason):
            if rename:
                ts = states[tgt_id]
                record(tgt, "edit", name=new_name, definition=new_def,
                       current_name=ts.name or tgt.name, current_definition=ts.definition or tgt.definition)
            st.session_state.merge_source = ""
            st.rerun()


# ------------------------------------------------------------------ Calibrate
def last_sample(tier: str) -> dict | None:
    if not SAMPLES.exists():
        return None
    lines = [json.loads(x) for x in SAMPLES.read_text(encoding="utf-8").splitlines() if x.strip()]
    return next((d for d in reversed(lines) if d["tier"] == tier), None)


def calibrate_screen() -> None:
    """Judge a random sample of one agent group with the swipe card; with no error in enough checks, apply the
    agent's verdict to the rest of the group on open rules. Sample verdicts also count in the trust table."""
    st.markdown("<div class='rule'><h2>Calibrate the agent</h2><p class='def'>Judge a random sample of the cases the "
                "agent is sure about. If it is right every time, you can apply its verdict to the rest of that group "
                "in one click, with a stated error bound.</p></div>", unsafe_allow_html=True)
    tier = st.radio("Group", ["sure_misfit", "sure_fit"] + [f"band:{b}" for b in ("s2", "s1", "s0")], key="chk_tier", horizontal=True,
                    format_func=lambda t: {"sure_misfit": "Agent sure: doesn't fit", "sure_fit": "Agent sure: fits"}.get(
                        t, f"Score band {t[6:]}"))
    if tier.startswith("band:"):
        band_calibration(tier)
        return
    pool = sample_pool(bundle, tier, states)
    open_rest = sample_pool(bundle, tier, states, open_only=True)
    st.caption(f"{len(pool)} cases in this group have no verdict of yours ({len(open_rest)} on open rules).")
    cur = last_sample(tier)
    c1, c2 = st.columns([0.3, 0.7], vertical_alignment="bottom")
    n = c1.number_input("Sample size", min_value=1, max_value=max(1, len(pool)), value=min(20, max(1, len(pool))),
                        key="chk_n")
    if c2.button("Draw a new sample", key="chk_draw", disabled=not pool):
        seed = int(dt.datetime.now().timestamp())
        ids = draw_sample(pool, int(n), seed)
        with SAMPLES.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                 "who": st.session_state.get("who", ""), "tier": tier, "seed": seed,
                                 "pool": len(pool), "cases": ids}) + "\n")
        st.rerun()
    if not cur:
        st.info("Draw a sample to start.")
        return
    sample = [tuple(x) for x in cur["cases"]]
    res = sample_result(bundle, sample, states)
    st.markdown(f"<div class='strip'><span class='todo'>{res['size'] - res['checked']} left</span>"
                f"<span class='fit'>{res['checked'] - res['wrong']} agent right</span>"
                f"<span class='misfit'>{res['wrong']} agent wrong</span></div>", unsafe_allow_html=True)
    if res["checked"]:
        st.caption(f"So far {res['checked']} checked, {res['wrong']} wrong: at 95% confidence the agent's error rate in "
                   f"this group is below {res['bound']:.0%}.")
    todo = [(c_, k) for c_, k in sample if k not in states[c_].case_verdicts]
    if todo:
        judge_sample_case(*todo[0], res)
        return
    apply_group_screen(tier, res, open_rest)


def judge_sample_case(card_id: str, case_id: str, res: dict) -> None:
    """The swipe card for the next case of a calibration sample, with right / wrong buttons."""
    card = bundle.card(card_id)
    r = next(x for x in case_rows(bundle, card, states[card_id], agent=bundle.agent(card)) if x["case_id"] == case_id)
    value = _swipe(card=card_payload(card, r, res["checked"] + 1, res["size"]), key="calib", default=None)
    if apply_deck_action(card, value, via="sample"):
        st.rerun()
    fits = bool((r["agent"] or {}).get("fits"))
    b1, b2 = st.columns(2)
    if b1.button("The agent is right", type="primary", use_container_width=True, key=f"chk-ok-{case_id}"):
        if deck_act(card, "fit" if fits else "misfit", case_id, (r["agent"] or {}).get("reason_code") or "other",
                    via="sample"):
            st.rerun()
    if b2.button("The agent is wrong", use_container_width=True, key=f"chk-no-{case_id}"):
        if deck_act(card, "misfit" if fits else "fit", case_id, "other", via="sample"):
            st.rerun()


def apply_group_screen(tier: str, res: dict, open_rest: list) -> None:
    """After a finished sample: apply the agent's verdict to the rest of the group once trust is earned."""
    lb = 1 - res["bound"] if res["checked"] else 0.0
    if lb >= TRUST_TARGET and open_rest:
        verdict = "accept" if tier == "sure_fit" else "reject"
        verdict_label = "fits" if verdict == "accept" else "doesn't fit"
        if st.button(f"Apply the agent's verdict ({verdict_label}) to the "
                     f"{len(open_rest)} remaining cases on open rules", type="primary", key="chk_apply"):
            by_card = {c.card_id: c for c in bundle.cards}
            for card_id, case_id in open_rest:
                card = by_card[card_id]
                code = agent_cases(bundle.agent(card)).get(case_id, {}).get("reason_code") or "other"
                record(card, "case", case_id=case_id, verdict=verdict, via="group",
                       reason_code=code if verdict == "reject" else "",
                       reason=f"agent group applied after a sample of {res['checked']} with 0 errors "
                              f"(error below {res['bound']:.0%}, 95%)")
            st.rerun()
    elif lb < TRUST_TARGET:
        st.info(f"The group can be applied when the agent's accuracy is at least {TRUST_TARGET:.0%} at "
                f"{TRUST_CONFIDENCE:.0%} confidence: {verdicts_needed(res['wrong'])} checks with {res['wrong']} wrong "
                f"(now {res['checked']}).")
    else:
        st.success("Sample done; no open cases left in this group.")


def band_calibration(tier: str) -> None:
    """Judge a random sample of one score band. Your verdicts count for the band's trust (Insights); once its lower
    bound reaches the target, the band's other cases are accepted automatically (1 in 10 still asked)."""
    band = tier[5:]
    pool = band_pool(bundle, band, anchors, states)
    v = band_agr.get(band, {"agree": 0, "disagree": 0})
    n = v["agree"] + v["disagree"]
    st.caption(f"{len(pool)} cases in band {band} have no verdict of yours. Your verdicts on this band so far: {n} "
               f"({v['disagree']} rejected); trusted at {verdicts_needed(v['disagree'])} with that many rejections"
               + (" — trusted now." if band in trusted_b else "."))
    cur = last_sample(tier)
    c1, c2 = st.columns([0.3, 0.7], vertical_alignment="bottom")
    k = c1.number_input("Sample size", min_value=1, max_value=max(1, len(pool)), value=min(NEED, max(1, len(pool))),
                        key="band_n")
    if c2.button("Draw a new sample", key="band_draw", disabled=not pool):
        seed = int(dt.datetime.now().timestamp())
        ids = draw_sample(pool, int(k), seed)
        with SAMPLES.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                 "who": st.session_state.get("who", ""), "tier": tier, "seed": seed,
                                 "pool": len(pool), "cases": ids}) + "\n")
        st.rerun()
    if not cur:
        st.info("Draw a sample to start.")
        return
    sample = [tuple(x) for x in cur["cases"]]
    res = band_sample_result(sample, states)
    st.markdown(f"<div class='strip'><span class='todo'>{res['size'] - res['checked']} left</span>"
                f"<span class='fit'>{res['checked'] - res['wrong']} fit</span>"
                f"<span class='misfit'>{res['wrong']} don't fit</span></div>", unsafe_allow_html=True)
    todo = [(c_, k_) for c_, k_ in sample if k_ not in states[c_].case_verdicts]
    if not todo:
        st.success("Sample done.")
        return
    card_id, case_id = todo[0]
    card = bundle.card(card_id)
    r = next(x for x in judge_lists(card)[0] if x["case_id"] == case_id)
    value = _swipe(card=card_payload(card, r, res["checked"] + 1, res["size"]), key="band-calib", default=None)
    if apply_deck_action(card, value, via="sample"):
        st.rerun()
    st.caption(r["score_line"])
    b1, b2 = st.columns(2)
    if b1.button("✓ Fits", type="primary", use_container_width=True, key=f"bchk-ok-{case_id}"):
        if deck_act(card, "fit", case_id, via="sample"):
            st.rerun()
    if b2.button("✕ Doesn't fit", use_container_width=True, key=f"bchk-no-{case_id}"):
        if deck_act(card, "misfit", case_id, (r["agent"] or {}).get("reason_code") or "other", via="sample"):
            st.rerun()


# ------------------------------------------------------------------ Insights
def insights_screen() -> None:
    sp = review_speed(bundle.decisions())
    c = counts(bundle)
    tiles = [(str(c.get("approved", 0)), "rules approved"), (str(c.get("proposed", 0)), "rules open"),
             (str(sp["lines"]), "decisions logged"),
             (f"{sp['median_s']:.0f} s" if sp["median_s"] is not None else "–", "median time per decision")]
    cols = st.columns(4)
    for col, (n, label) in zip(cols, tiles):
        col.markdown(f"<div class='tile'><div class='n'>{esc(n)}</div><div class='l'>{esc(label)}</div></div>",
                     unsafe_allow_html=True)
    st.markdown("#### Can the agent be trusted?")
    st.caption(f"A group acts on its own only when, at {TRUST_CONFIDENCE:.0%} confidence, it agrees with at least "
               f"{TRUST_TARGET:.0%} of your explicit verdicts (clicks, sample checks, audits, exclusions; not the "
               f"unreviewed cases of approved rules): {NEED} verdicts with none against it, "
               f"{verdicts_needed(1)} with one. Trusted now: "
               + (", ".join(TIER_LABEL.get(t, t) for t in sorted(trusted)) or "none") + ".")
    rows = []
    for t, v in list(agr["tiers"].items()) + [("cards", agr["cards"])]:
        n = v["agree"] + v["disagree"]
        rows.append({"agent group": TIER_LABEL.get(t, "Whole rules (approve / reject)"), "your verdicts": n,
                     "agent agreed": v["agree"], "rate": f"{v['agree'] / n:.0%}" if n else "–",
                     "lower bound": f"{lower_bound(v['agree'], n):.0%}" if n else "–",
                     "trusted": "yes" if t in trusted else ""})
    st.dataframe(rows, hide_index=True, use_container_width=True)
    st.markdown("#### Score bands (automatic acceptance)")
    st.caption("A case's score counts the independent signals that agree it is a real case of its category: two or "
               "more automatic detectors, and, for validity and amendment, an EU Publications Office (Cellar) fact tied "
               "to the same sentence. The agent's own opinion is shown but not scored. A trusted band's cases are "
               f"accepted automatically; 1 in {AUDIT_EVERY} is still asked (audit).")
    autos = auto_accepted(bundle, states)
    pace = sp["median_s"] or 0
    band_rows = []
    for b in ("s0", "s1", "s2"):
        v = band_agr.get(b, {"agree": 0, "disagree": 0, "by_category": {}})
        n = v["agree"] + v["disagree"]
        n_auto = sum(1 for x in autos if x[2] == b)
        status = "trusted" if b in trusted_b else ("lost" if n_auto else "learning")
        band_rows.append({"band": b, "open cases": len(band_pool(bundle, b, anchors, states)), "your verdicts": n,
                          "accepted": v["agree"], "lower bound": f"{lower_bound(v['agree'], n):.0%}" if n else "–",
                          "status": status, "auto-accepted": n_auto,
                          "rejected": v["disagree"], "minutes saved": round(n_auto * pace / 60, 1)})
    st.dataframe(band_rows, hide_index=True, use_container_width=True)
    with st.expander("Band verdicts by category"):
        st.dataframe([{"band": b, "category": CATEGORY_LABEL.get(cat, cat), **cv}
                      for b, v in sorted(band_agr.items()) for cat, cv in sorted(v["by_category"].items())],
                     hide_index=True, use_container_width=True)
    rej = rejections(bundle, states)
    a, b, c3 = st.columns(3)
    a.markdown("#### Why cases are rejected")
    a.dataframe([{"reason": REJECT_REASONS.get(k, k), "n": n} for k, n in rej["reason"].items()], hide_index=True,
                use_container_width=True)
    b.markdown("#### By category")
    b.dataframe([{"category": CATEGORY_LABEL.get(k, k), "n": n} for k, n in rej["category"].items()], hide_index=True,
                use_container_width=True)
    c3.markdown("#### Detectors: share kept")
    c3.dataframe([{"detector": k.replace("_", " "), "kept": v["accept"], "rejected": v["reject"],
                   "precision": v["precision"]} for k, v in rej["detector_precision"].items()], hide_index=True,
                 use_container_width=True)


if screen == "merge":
    merge_screen()
elif screen == "calibrate":
    calibrate_screen()
elif screen == "insights":
    insights_screen()
else:
    review_screen()
