"""P3: what the review dashboard shows, without Streamlit (so it can be tested offline).

The dashboard (dashboard/app.py) reads one P2 output folder: cards.json, cases.jsonl, rules.json (optional)
and writes decisions.jsonl next to them.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .cards import Card, read_cards
from .cases import Case, read_cases
from .decisions import CardState, card_states, merged_cases, read

EURLEX = "https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:{celex}"
_QUOTE = re.compile(r'eo:quote\s+"((?:[^"\\]|\\.)*)"')


def eurlex_link(celex: str) -> str:
    return EURLEX.format(celex=celex)


@dataclass
class Bundle:
    folder: Path
    cards: list[Card]
    cases: dict[str, Case]
    rules: dict[str, dict] = field(default_factory=dict)

    @property
    def decisions_path(self) -> Path:
        return self.folder / "decisions.jsonl"

    def decisions(self) -> list[dict]:
        return read(self.decisions_path)

    def states(self) -> dict[str, CardState]:
        return card_states(self.cards, self.decisions())

    def card(self, card_id: str) -> Card | None:
        return next((c for c in self.cards if c.card_id == card_id), None)

    def merged(self, states: dict[str, CardState] | None = None) -> dict[str, list[tuple[str, str]]]:
        """target card id -> [(case_id, source card id)] for the cases merged into it."""
        return merged_cases(self.cards, states if states is not None else self.states())


def load_bundle(folder: str | Path) -> Bundle:
    folder = Path(folder)
    rules_path = folder / "rules.json"
    rules = json.loads(rules_path.read_text(encoding="utf-8")) if rules_path.exists() else {}
    return Bundle(folder=folder, cards=read_cards(folder / "cards.json"),
                  cases={c.case_id: c for c in read_cases(folder / "cases.jsonl")}, rules=rules)


MAPPING_LABEL = {"reuse": "uses existing terms", "align": "aligns to a standard term", "new": "new term"}


def badges(card: Card) -> list[str]:
    """Short labels for the queue and the card caption (T21: plain words; the merge hint is a link instead)."""
    out = [card.category, MAPPING_LABEL.get(card.mapping.get("decision", ""), card.mapping.get("decision", "?"))]
    out.append("✅ gate passed" if card.gate.get("passed") else "❌ needs rework")
    if card.origin == "seed":
        out.append("from the LegalRuleML / CDM studies")
    if "nested-pending" in card.tags:
        out.append("nested: decision pending")
    return out


def queue(bundle: Bundle, view: str = "queue", categories: list[str] | None = None) -> list[tuple[Card, CardState]]:
    """Cards for a view, ranked by acts then cases.

    queue = gate passed and not decided; rework = gate failed (any status); decided = has a decision; all.
    Seed cards stay at the top of the queue (they hold terms the T17 build already uses).
    """
    states = bundle.states()
    rows = []
    for c in bundle.cards:
        s = states[c.card_id]
        passed = bool(c.gate.get("passed"))
        keep = {"queue": passed and s.status == "proposed", "rework": not passed,
                "decided": s.status != "proposed", "all": True}[view]
        if keep and (not categories or c.category in categories):
            rows.append((c, s))
    rows.sort(key=lambda cs: (cs[0].origin != "seed", -cs[0].support_acts, -cs[0].support_cases, cs[0].card_id))
    return rows


# ------------------------------------------------------------------ readable lines (T21 plan §1)
RUN_NAMES = {"agentA2": "agent A2", "pipe15": "pipeline fix 1–5", "agentP1": "agent P1"}
KIND_WORDS = {"duties": ("Duty", "must"), "permissions": ("Permission", "may"), "prohibitions": ("Prohibition", "must not")}
OPERATOR_WORDS = {"eq": "", "neq": "≠", "lt": "<", "lteq": "≤", "gt": ">", "gteq": "≥", "isA": "is a",
                  "isAnyOf": "any of", "isNoneOf": "none of", "isAllOf": "all of", "isPartOf": "part of"}
TEXT_OPERANDS = {"condition", "purpose", "procedure", "event", "legalBasis", "recipient"}
WEAK_OVERLAP = 0.70          # word-overlap matches below this go behind "weak matches" [threshold is a guess]
_OVERLAP = re.compile(r"word overlap (\d+)%")


def constraint_text(c: dict) -> str:
    """'by 31 December 2014' style: a text condition is its own words; a measured one is 'operand op value unit'."""
    left, op, right = c.get("left_operand", ""), c.get("operator", ""), str(c.get("right_operand", "")).strip()
    unit = f" {c['unit']}" if c.get("unit") else ""
    if left in TEXT_OPERANDS and op in ("eq", ""):
        return right if left == "condition" else f"{left}: {right}"
    word = OPERATOR_WORDS.get(op, op)
    return f"{left} {word} {right}{unit}".replace("  ", " ").strip()


def rule_line(rule: dict, kind: str) -> str:
    """One readable line for an extracted rule (all rows carry the same 7 fields; constraints may be absent)."""
    head, verb = KIND_WORDS.get(kind, (kind.rstrip("s").capitalize() or "Rule", ""))
    label = (rule.get("action_label") or "").replace("_", " ").strip()
    action = rule.get("action") or ""
    act = f'"{label}"' + (f" (odrl:{action})" if action else "") if label else (f"odrl:{action}" if action else "?")
    parts = [head, rule.get("party") or "(no party)", f"{verb} {act}".strip()]
    if rule.get("action_object"):
        parts.append(f"object: {rule['action_object']}")
    cons = [constraint_text(c) for c in (rule.get("constraints") or [])]
    if cons:
        parts.append("if: " + "; ".join(x for x in cons if x))
    line = " · ".join(parts)
    return line + (" (annex)" if rule.get("provision") == "annex" else "")


def _overlap(how: str) -> float | None:
    m = _OVERLAP.search(how or "")
    return int(m.group(1)) / 100 if m else None


def extracted_lines(extracted: list[dict]) -> list[dict]:
    """Group the extracted rows by their readable line: the same rule from several runs is shown once.

    Each item: line, runs (display names), how ('linked by detector' or 'matched by word overlap 93%'),
    weak (only word-overlap matches, all below WEAK_OVERLAP)."""
    groups: dict[str, dict] = {}
    for e in extracted:
        line = rule_line(e.get("rule", {}), e.get("kind", ""))
        g = groups.setdefault(line, {"line": line, "runs": [], "linked": False, "best": 0.0})
        run = RUN_NAMES.get(e.get("run", ""), e.get("run", ""))
        if run not in g["runs"]:
            g["runs"].append(run)
        if e.get("how") == "linked":
            g["linked"] = True
        else:
            g["best"] = max(g["best"], _overlap(e.get("how", "")) or 0.0)
    out = []
    for g in groups.values():
        how = "linked by detector" if g["linked"] else f"matched by word overlap {round(g['best'] * 100)}%"
        out.append({"line": g["line"], "runs": g["runs"], "how": how,
                    "weak": not g["linked"] and g["best"] < WEAK_OVERLAP})
    return out


def gold_line(g: dict) -> str:
    parts = [g.get("rule_type", "?"), g.get("assignee") or "-", g.get("action") or "-", g.get("target") or "-"]
    if g.get("constraints"):
        parts.append(f"if: {g['constraints']}")
    if g.get("exception_of"):
        parts.append(f"exception of {g['exception_of']}")
    line = f"Gold {g.get('gold_id', '?')}" + (f" ({g['article']})" if g.get("article") else "") + ": " + " · ".join(parts)
    flags = [f.strip() for f in (g.get("flags") or "").split(";") if f.strip()]
    return line + (f" · flags: {', '.join(flags)}" if flags else "")


VERDICT_ICON = {"accept": "✅", "reject": "❌", None: "⚪"}


def _case_verdict(cid: str, state: CardState | None) -> tuple[str | None, str, str]:
    """(verdict, reason, source): the last `case` line wins; else a case excluded by an old approve_partial
    shows as rejected; else unreviewed."""
    if state is None:
        return None, "", ""
    v = state.case_verdicts.get(cid)
    if v:
        return v.get("verdict"), v.get("reason", ""), "case"
    if cid in state.cases_out:
        return "reject", state.reason, "approve_partial"
    return None, "", ""


def case_rows(bundle: Bundle, card: Card, state: CardState | None = None,
              merged: list[tuple[str, str]] | None = None) -> list[dict]:
    """One row per case of the card (own cases, then cases merged in from other cards), for the case cards."""
    out = []
    pairs = [(cid, "") for cid in card.case_ids] + list(merged or [])
    for cid, src_id in pairs:
        src = bundle.card(src_id) if src_id else card
        src = src or card
        c = bundle.cases.get(cid)
        r = bundle.rules.get(cid, {})
        if c is None:                      # seed cards cite gold rows, not P2 cases: quote from the example
            ex = next((e.get("turtle", "") for e in src.examples if e.get("case_id") == cid), "")
            m = _QUOTE.search(ex)
            row = {"case_id": cid, "act": cid.split("-")[0], "article": "", "why": "gold row (T17 L1 graph)",
                   "quote": m.group(1).replace('\\"', '"') if m else "", "detectors": "",
                   "link": eurlex_link(cid.split("-")[0]), "extracted": [], "gold": []}
        else:
            row = {"case_id": cid, "act": c.CELEX, "article": c.article, "quote": c.quote,
                   "why": " / ".join(c.whys[:2]), "detectors": ", ".join(c.detectors),
                   "link": eurlex_link(c.CELEX), "extracted": r.get("extracted", []), "gold": r.get("gold", [])}
        verdict, vreason, vsource = _case_verdict(cid, state)
        lines = extracted_lines(row["extracted"])
        snippet = row["quote"][:80] + ("…" if len(row["quote"]) > 80 else "")
        row.update({
            "from_card": src_id, "verdict": verdict, "verdict_reason": vreason, "verdict_source": vsource,
            "flagged_by": ", ".join(d.replace("_", " ") for d in row["detectors"].split(", ") if d),
            "lines": [x for x in lines if not x["weak"]], "weak_lines": [x for x in lines if x["weak"]],
            "gold_lines": [gold_line(g) for g in row["gold"]],
            "examples": [e for e in src.examples if e.get("case_id") == cid],
            "header": f"{VERDICT_ICON[verdict]} {row['act']} {row['article']} — {snippet}".replace("  ", " "),
        })
        out.append(row)
    return out


def decision_summary(card: Card, state: CardState, merged: list[tuple[str, str]] | None = None) -> dict:
    """What the card's Approve button writes, from the per-case verdicts (T21 plan §2.2).

    Own cases: rejected ones go to ``cases_out`` (approve_partial), unreviewed ones count as accepted, as before.
    Merged-in cases are not in the approve line; they count only with an accept on this card.
    ``stale``: the card is approved but its approval excludes other cases than are now rejected."""
    own_v = {cid: _case_verdict(cid, state)[0] for cid in card.case_ids}
    rejected = sorted(c for c, v in own_v.items() if v == "reject")
    accepted = [c for c, v in own_v.items() if v == "accept"]
    unreviewed = [c for c, v in own_v.items() if v is None]
    m_ids = [cid for cid, _ in (merged or [])]
    m_acc = [c for c in m_ids if state.case_verdicts.get(c, {}).get("verdict") == "accept"]
    m_rej = [c for c in m_ids if state.case_verdicts.get(c, {}).get("verdict") == "reject"]
    m_open = [c for c in m_ids if c not in m_acc and c not in m_rej]
    possible = len(rejected) < len(card.case_ids)
    action = "approve_partial" if rejected else "approve"
    label = "Approve" if not rejected else f"Approve without the {len(rejected)} rejected case(s)"
    if unreviewed:
        label += f" ({len(unreviewed)} unreviewed count as accepted)"
    stale = state.status == "approved" and sorted(state.cases_out) != rejected
    return {"accepted": len(accepted), "rejected": len(rejected), "unreviewed": len(unreviewed),
            "merged_accepted": len(m_acc), "merged_rejected": len(m_rej), "merged_open": len(m_open),
            "action": action, "cases_out": rejected, "possible": possible, "label": label, "stale": stale}


# ------------------------------------------------------------------ in-place edits and merging (T21 plan §2.3, §2.4)
def _text_of(card: Card, states: dict[str, CardState]) -> str:
    s = states.get(card.card_id)
    return f"{(s.name if s else '') or card.name} {(s.definition if s else '') or card.definition}"


def duplicate_check(bundle: Bundle, states: dict[str, CardState], card_id: str, name: str, definition: str,
                    threshold: float | None = None) -> list[tuple[str, str, float]]:
    """The gate's near-duplicate test (gate.py check 6: TF-IDF of name + definition, similarity ≥ 0.5) rerun for
    an edited name / definition against every other card that is not merged away. Only a warning in the UI."""
    from .cluster import similarity_matrix, tokens
    from .gate import DUPLICATE_SIM
    thr = DUPLICATE_SIM if threshold is None else threshold
    others = [c for c in bundle.cards if c.card_id != card_id and states.get(c.card_id, CardState()).status != "merged"]
    if not others:
        return []
    docs = [tokens(f"{name} {definition}")] + [tokens(_text_of(o, states)) for o in others]
    sims = similarity_matrix(docs)[0, 1:]
    hits = [(o.card_id, (states[o.card_id].name if o.card_id in states else "") or o.name, float(s))
            for o, s in zip(others, sims) if s >= thr]
    return sorted(hits, key=lambda h: (-h[2], h[0]))


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


ACT_WEIGHT = 0.5


def merge_candidates(bundle: Bundle, states: dict[str, CardState], card_id: str) -> list[dict]:
    """Other cards ranked as merge targets for ``card_id``: score = text similarity of name + definition
    (TF-IDF, cluster.py) + shared mapping terms (Jaccard) + 0.5 × shared acts (Jaccard); each criterion is
    returned so the screen can show it. Cards merged away are not offered."""
    from .cluster import similarity_matrix, tokens
    from .gate import expand
    cards = [c for c in bundle.cards if c.card_id == card_id or states.get(c.card_id, CardState()).status != "merged"]
    idx = next((i for i, c in enumerate(cards) if c.card_id == card_id), None)
    if idx is None:
        return []
    sim = similarity_matrix([tokens(_text_of(c, states)) for c in cards])[idx]
    me = cards[idx]
    my_terms = {expand(t) for t in me.mapping.get("terms", [])}
    out = []
    for i, c in enumerate(cards):
        if i == idx:
            continue
        terms = _jaccard(my_terms, {expand(t) for t in c.mapping.get("terms", [])})
        acts = _jaccard(set(me.acts), set(c.acts))
        s = states.get(c.card_id, CardState())
        out.append({"card_id": c.card_id, "name": s.name or c.name, "text": round(float(sim[i]), 3),
                    "terms": round(terms, 3), "acts": round(acts, 3),
                    "score": round(float(sim[i]) + terms + ACT_WEIGHT * acts, 3),
                    "status": s.status, "gate_passed": bool(c.gate.get("passed")),
                    "suggested": me.gate.get("merge_suggestion") == c.card_id})
    out.sort(key=lambda r: (-r["score"], r["card_id"]))
    return out


def merge_effect(bundle: Bundle, states: dict[str, CardState], source_id: str, target_id: str) -> dict:
    """What a merge of ``source_id`` into ``target_id`` touches: the source's cases (with their lines) that join
    the target as cases to review, the ones the target already has, and the target's status."""
    src, tgt = bundle.card(source_id), bundle.card(target_id)
    if src is None or tgt is None:
        return {"moving": [], "already_on_target": [], "target_status": "", "source_status": ""}
    already = [c for c in src.case_ids if c in tgt.case_ids]
    rows = [r for r in case_rows(bundle, src) if r["case_id"] not in already]
    return {"moving": rows, "already_on_target": already,
            "target_status": states.get(target_id, CardState()).status,
            "source_status": states.get(source_id, CardState()).status}


def counts(bundle: Bundle) -> dict:
    states = bundle.states()
    out = {"cards": len(bundle.cards), "gate passed": sum(1 for c in bundle.cards if c.gate.get("passed"))}
    for s in states.values():
        out[s.status] = out.get(s.status, 0) + 1
    return out
