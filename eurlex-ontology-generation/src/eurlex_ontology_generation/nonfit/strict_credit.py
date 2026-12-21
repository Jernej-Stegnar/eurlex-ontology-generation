"""Stricter M3 statement credit (``m3_credit --strict``; BACKLOG item 22, Jernej 2026-12-21).

The default credit (m3_credit.credit) lets a statement credit every `none` row its quote overlaps, and on acts
without a gold graph it checks the statement's fields against the statement's own quote. A statement taken from
the act text meets that wording check by construction, and one long sentence ("Annex II is amended as follows:
...") can overlap several gold rows. The strict mode closes both gaps:

1. One statement, one row: rows and statements are paired by maximum one-to-one matching, so a statement credits
   at most one gold row.
2. Fields against the gold row: where T17's gold graph has the row's facts they decide (as in the default mode);
   elsewhere the statement must agree with the gold row's own fields, not with its own quote:
   - validity: the kind's drafting formula appears in the gold row (quote, action or constraints), and a calendar
     date the statement carries is one the gold row writes;
   - amendment: the operation's verb appears in the gold row, and the article or annex the statement names
     ("Art. 26a" -> "article 26a") appears in the gold row's target or quote.
3. Statements that overlap no gold row of their act are counted per source (cellar / text): the spurious share.

Plan and bars: Claude/results/research/t16-text-statements-plan-2026-12-21.md.
"""

from __future__ import annotations

import re

import pandas as pd

from .catalog import FLAG_CONSTRUCT
from .construct_eval import KIND_IRI, KIND_WORDS, MONTHS, OP_CODE
from .evaluate import quotes_overlap
from .record import norm

_DATE = re.compile(
    r"\b(\d{1,2}) (" + "|".join(MONTHS) + r") (\d{4})\b|\b(\d{4})-(\d{2})-(\d{2})\b"
)
_TRUE = ("true", "1")


def _flags(s: str) -> set[str]:
    return {x.strip() for x in str(s or "").split(";") if x.strip()}


def row_text(row: dict) -> str:
    """The gold row's own words: quote, action, target and constraints, lower case."""
    keys = ("quote", "action", "target", "constraints")
    return " ".join(str(row.get(k) or "") for k in keys).lower()


def dates_in(text: str) -> set[str]:
    """ISO dates written in ``text`` ("1 March 2010" or "2010-03-01")."""
    out = set()
    for m in _DATE.finditer(text.lower()):
        if m.group(1):
            mo = MONTHS.index(m.group(2)) + 1
            out.add(f"{int(m.group(3)):04d}-{mo:02d}-{int(m.group(1)):02d}")
        else:
            out.add(f"{m.group(4)}-{m.group(5)}-{m.group(6)}")
    return out


def location_heads(loc: str) -> set[str]:
    """Article or annex heads of a statement's location: 'Art. 152(5); Art. 152(6)' -> {'article 152'};
    'Annex II, point 3' -> {'annex ii'}; empty for no named location ('whole act', 'act')."""
    text = re.sub(r"\bart\.\s*", "article ", str(loc or "").lower())
    return {
        f"{m.group(1)} {m.group(2)}"
        for m in re.finditer(r"\b(article|annex)\s+([0-9a-z]+)\b", text)
    }


def fields_agree(stmt: dict, row: dict, fact: dict) -> bool:
    """The statement's kind, date, operation and location agree with the gold row (or its gold-graph facts)."""
    construct, kind = stmt.get("construct"), stmt.get("kind") or ""
    if construct == "validity" and fact.get("validity_kind"):
        return KIND_IRI.get(kind) == fact["validity_kind"] and (
            not fact.get("date") or stmt.get("date") == fact["date"]
        )
    if construct == "amendment" and fact.get("operations"):
        return OP_CODE.get(kind) in fact["operations"]
    text = row_text(row)
    rx = KIND_WORDS.get(kind)
    if rx is None or not re.search(rx, text):
        return False
    if construct == "validity":
        # a date the statement writes must be one the gold row writes (a statement whose quote fixes the date
        # by an expression, "on the date of its adoption", carries no date and is not held to one)
        return not stmt.get("date") or stmt["date"] in dates_in(text)
    heads = location_heads(stmt.get("location"))
    return not heads or any(h in text for h in heads)


def _match(adj: list[list[int]]) -> dict[int, int]:
    """Maximum one-to-one matching rows -> statements (augmenting paths); returns {row: statement}."""
    owner: dict[int, int] = {}

    def augment(u: int, seen: set[int]) -> bool:
        for v in adj[u]:
            if v in seen:
                continue
            seen.add(v)
            if v not in owner or augment(owner[v], seen):
                owner[v] = u
                return True
        return False

    for u in range(len(adj)):
        augment(u, set())
    return {u: v for v, u in owner.items()}


def credit_strict(
    gs: pd.DataFrame, statements: list[dict], facts: dict[str, dict]
) -> pd.DataFrame:
    """As m3_credit.credit (same columns), with one-to-one pairing and fields checked against the gold row."""
    gs = gs.fillna("").copy()
    found = gs["found"].astype(str).str.lower().isin(_TRUE)
    in_input = gs["in_input"].astype(str).str.lower().isin(_TRUE)
    open_rows = [
        i
        for i, r in gs.iterrows()
        if r["rule_type"] == "none" and in_input[i] and not found[i]
    ]
    adj, covered = [], {}
    for i in open_rows:
        r = gs.loc[i]
        constructs = {
            FLAG_CONSTRUCT[f] for f in _flags(r["flags"]) if f in FLAG_CONSTRUCT
        }
        gq = norm(r["quote"])
        over = [
            j
            for j, s in enumerate(statements)
            if s["CELEX"] == r["CELEX"]
            and s.get("construct") in constructs
            and quotes_overlap(gq, s["nq"])
        ]
        covered[i] = bool(over)
        fact = facts.get(r["gold_id"], {})
        adj.append([j for j in over if fields_agree(statements[j], r.to_dict(), fact)])
    pairs = _match(adj)
    cred = pd.Series(False, index=gs.index)
    note = pd.Series("", index=gs.index)
    for k, i in enumerate(open_rows):
        if k in pairs:
            s = statements[pairs[k]]
            cred[i] = True
            note[i] = (
                f"{s['construct']}/{s.get('kind')} in {s['chunk_id']} ({s.get('source', '')})"
            )
        elif adj[k]:
            note[i] = (
                "covered, but its statement credits another row (one statement, one row)"
            )
        elif covered[i]:
            note[i] = "covered but fields differ from the gold row"
    gs["credited"], gs["credit_note"] = cred, note
    gs["found_m3"] = found | gs["credited"]
    gs["in_input_b"] = in_input
    return gs


def spurious(gs: pd.DataFrame, statements: list[dict]) -> dict[str, dict]:
    """Per statement source: statements of the gold acts, and those overlapping no gold row of their act."""
    quotes: dict[str, list[str]] = {}
    for r in gs.fillna("").itertuples():
        quotes.setdefault(r.CELEX, []).append(norm(r.quote))
    out: dict[str, dict] = {}
    for s in statements:
        if s["CELEX"] not in quotes:
            continue
        d = out.setdefault(
            s.get("source") or "unknown", {"statements": 0, "no_gold_row": 0}
        )
        d["statements"] += 1
        d["no_gold_row"] += not any(
            quotes_overlap(q, s["nq"]) for q in quotes[s["CELEX"]]
        )
    return out
