"""P3: the append-only decision log behind the review dashboard (plan §2.4).

Every click is one JSON line in ``decisions.jsonl``: when, who, which card at which version and content
hash, the action, the reason and which cases are in or out. Lines are only ever appended; the current
state of a card is replayed from the log (``card_states``), so each term that enters the ontology traces
back to the decision and the source sentences.

Actions:
- ``approve``: the card is accepted for all its cases;
- ``approve_partial``: accepted, but the ticked cases (``cases_out``) are excluded;
- ``reject``: a reason is required;
- ``edit``: a new name and/or definition (raises the card version);
- ``merge``: the card's cases go to another card (``merge_into``);
- ``one_off``: no construct; the cases stay free-text ``eo:condition`` (the meeting expects such cases);
- ``reopen``: back to proposed (to undo a click; the earlier line stays in the log).
"""
from __future__ import annotations

import datetime as dt
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from .cards import Card

ACTIONS = ("approve", "approve_partial", "reject", "edit", "merge", "one_off", "reopen")
STATUS_OF = {"approve": "approved", "approve_partial": "approved", "reject": "rejected", "merge": "merged",
             "one_off": "one-off", "reopen": "proposed"}


class DecisionError(ValueError):
    pass


def make_decision(card: Card, action: str, *, who: str, reason: str = "", cases_out: list[str] | None = None,
                  name: str | None = None, definition: str | None = None, merge_into: str = "",
                  known_cards: set[str] | None = None, version: int = 1, now: dt.datetime | None = None) -> dict:
    """Build and validate one decision line (does not write it)."""
    if action not in ACTIONS:
        raise DecisionError(f"unknown action {action!r}")
    if not (who or "").strip():
        raise DecisionError("who is required")
    cases_out = sorted(set(cases_out or []))
    unknown = [c for c in cases_out if c not in card.case_ids]
    if unknown:
        raise DecisionError(f"cases not on this card: {unknown}")
    if action == "reject" and not reason.strip():
        raise DecisionError("a rejection needs a reason")
    if action == "approve_partial" and not cases_out:
        raise DecisionError("tick at least one case to exclude, or use approve")
    if action == "approve_partial" and len(cases_out) >= len(card.case_ids):
        raise DecisionError("all cases excluded: use reject or one_off instead")
    if action == "approve" and cases_out:
        raise DecisionError("approve takes no excluded cases: use approve_partial")
    if action == "merge":
        if not merge_into or merge_into == card.card_id:
            raise DecisionError("merge needs another card to merge into")
        if known_cards is not None and merge_into not in known_cards:
            raise DecisionError(f"no card {merge_into!r}")
    edits = {}
    if action == "edit":
        if name is not None and name.strip() and name.strip() != card.name:
            edits["name"] = name.strip()
        if definition is not None and definition.strip() and definition.strip() != card.definition:
            edits["definition"] = definition.strip()
        if not edits:
            raise DecisionError("edit changes nothing")
    cases_in = [c for c in card.case_ids if c not in cases_out] if action in ("approve", "approve_partial") else []
    return {
        "at": (now or dt.datetime.now(dt.timezone.utc)).isoformat(timespec="seconds"),
        "who": who.strip(), "card_id": card.card_id, "card_version": version, "card_hash": card.content_hash(),
        "action": action, "reason": reason.strip(), "cases_in": cases_in, "cases_out": cases_out,
        "merge_into": merge_into, "edits": edits,
    }


def append(path: str | Path, decision: dict) -> None:
    """Append one line and flush it to disk. The file is never rewritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(decision, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def read(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


@dataclass
class CardState:
    status: str = "proposed"
    version: int = 1
    name: str = ""
    definition: str = ""
    cases_out: list[str] = field(default_factory=list)
    merge_into: str = ""
    reason: str = ""
    history: list[dict] = field(default_factory=list)


def card_states(cards: list[Card], decisions: list[dict]) -> dict[str, CardState]:
    """Replay the log: the last status decision wins, edits accumulate and raise the version."""
    states = {c.card_id: CardState(name=c.name, definition=c.definition) for c in cards}
    for d in decisions:
        s = states.get(d["card_id"])
        if s is None:                       # a card that no longer exists (re-clustered): keep it visible
            s = states[d["card_id"]] = CardState(status="orphaned")
        s.history.append(d)
        if d["action"] == "edit":
            s.name = d["edits"].get("name", s.name)
            s.definition = d["edits"].get("definition", s.definition)
            s.version += 1
            continue
        s.status = STATUS_OF[d["action"]]
        s.cases_out = list(d.get("cases_out", [])) if d["action"] == "approve_partial" else []
        s.merge_into = d.get("merge_into", "") if d["action"] == "merge" else ""
        s.reason = d.get("reason", "")
    return states
