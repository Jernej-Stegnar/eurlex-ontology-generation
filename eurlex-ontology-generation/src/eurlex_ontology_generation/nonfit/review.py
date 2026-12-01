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
from .decisions import CardState, card_states, read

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


def load_bundle(folder: str | Path) -> Bundle:
    folder = Path(folder)
    rules_path = folder / "rules.json"
    rules = json.loads(rules_path.read_text(encoding="utf-8")) if rules_path.exists() else {}
    return Bundle(folder=folder, cards=read_cards(folder / "cards.json"),
                  cases={c.case_id: c for c in read_cases(folder / "cases.jsonl")}, rules=rules)


def badges(card: Card) -> list[str]:
    out = [card.category, card.mapping.get("decision", "?")]
    out.append("gate ok" if card.gate.get("passed") else "needs rework")
    if card.origin == "seed":
        out.append("seed (T5/T6/T17)")
    if "nested-pending" in card.tags:
        out.append("nested: decision pending")
    if card.gate.get("merge_suggestion"):
        out.append(f"merge into {card.gate['merge_suggestion']}?")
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


def case_rows(bundle: Bundle, card: Card) -> list[dict]:
    """One row per case of the card, for the case table."""
    out = []
    for cid in card.case_ids:
        c = bundle.cases.get(cid)
        r = bundle.rules.get(cid, {})
        if c is None:                      # seed cards cite gold rows, not P2 cases: quote from the example
            ex = next((e.get("turtle", "") for e in card.examples if e.get("case_id") == cid), "")
            m = _QUOTE.search(ex)
            out.append({"case_id": cid, "act": cid.split("-")[0], "article": "", "why": "gold row (T17 L1 graph)",
                        "quote": m.group(1).replace('\\"', '"') if m else "",
                        "link": eurlex_link(cid.split("-")[0]), "extracted": [], "gold": []})
            continue
        out.append({"case_id": cid, "act": c.CELEX, "article": c.article, "quote": c.quote,
                    "why": " / ".join(c.whys[:2]), "detectors": ", ".join(c.detectors),
                    "link": eurlex_link(c.CELEX), "extracted": r.get("extracted", []), "gold": r.get("gold", [])})
    return out


def counts(bundle: Bundle) -> dict:
    states = bundle.states()
    out = {"cards": len(bundle.cards), "gate passed": sum(1 for c in bundle.cards if c.gate.get("passed"))}
    for s in states.values():
        out[s.status] = out.get(s.status, 0) + 1
    return out
