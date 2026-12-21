"""T25 metric set A: a confidence score per case and the score bands the review dashboard can trust.

Design: Claude/results/research/t25-confidence-metrics-2026-12-09.md; build plan:
Claude/results/research/t25-set-a-build-plan-2026-12-10.md (Jernej chose set A on 2026-12-10).

Two independent evidence families vote on whether a case really is a provision of its category:
- **text cues**: at least ``TEXT_CUE_MIN`` distinct automatic detectors flag it (gold- and Cellar-sourced
  detectors left out, they are not independent of the reference). Backtest on gold: 25/28 confirmed vs 14/28 for
  the rest. Votes and extractor runs move with it (they select the same cases), so they are shown, not counted.
- **outside fact**: for validity and amendment cases, a Cellar fact anchored to a sentence of the act
  (nonfit/statements.py) whose sentence overlaps the case quote and whose construct is the case's category.
The agent's own fit verdict is shown on the case but is not part of the score (set A).

``score`` = agreeing families (0-2); the **band** is ``s<score>``. Bands are keyed by score only, because a band
split by category is too small to earn trust today (the largest holds 17 cases; trust needs 29 verdicts).

Gates: a case that fails one has no score and is never auto-accepted: the quote is verified in the act, the card
passed the automatic check, the case's category is the card's category, the card is open or approved.

    uv run python -m eurlex_ontology_generation.nonfit.confidence <cards dir> --facts-dir DIR --source DIR [--fetch]
writes ``cellar_anchors.json`` (the anchored Cellar statements per act) into the cards folder; $0, no LLM.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from ..ontology_build.cellar_fetch import cached_facts
from .statements import statements_for_act

TEXT_CUE_MIN = 2
# detector name prefixes that come from the reference or from Cellar
NOT_INDEPENDENT = ("gold", "cellar")
CELLAR_CATEGORIES = ("validity", "amendment")
ANCHORS_FILE = "cellar_anchors.json"
_WORD = re.compile(r"\w+", re.U)


def text_cues(case) -> list[str]:
    """The independent automatic detectors that flagged the case."""
    return [d for d in (case.detectors or []) if not d.startswith(NOT_INDEPENDENT)]


def _words(s: str) -> list[str]:
    return _WORD.findall((s or "").lower())


def overlaps(a: str, b: str, min_share: float = 0.6) -> bool:
    """True when one text contains the other (normalised), or they share ≥ ``min_share`` of the shorter's words."""
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return False
    ja, jb = " ".join(wa), " ".join(wb)
    if ja in jb or jb in ja:
        return True
    short, long_ = (wa, set(wb)) if len(wa) <= len(wb) else (wb, set(wa))
    return sum(w in long_ for w in short) / len(short) >= min_share


def cellar_agrees(case, anchors: dict[str, list[dict]]) -> bool | None:
    """None when the family does not apply (category without Cellar facts, or no facts for the act)."""
    if case.category not in CELLAR_CATEGORIES:
        return None
    stmts = anchors.get(case.CELEX)
    if stmts is None:
        return None
    return any(
        s.get("construct") == case.category and overlaps(case.quote, s.get("quote", ""))
        for s in stmts
    )


def gates(case, card, status: str) -> list[str]:
    """Names of the gates the case fails on this card (empty = may be scored and auto-accepted)."""
    failed = []
    if case is None:
        return ["no case record"]
    if not getattr(case, "verified", False):
        failed.append("quote not verified")
    if not card.gate.get("passed"):
        failed.append("card failed the automatic check")
    if case.category != card.category:
        failed.append("case category differs from the card's")
    if status not in ("proposed", "approved"):
        failed.append(f"card is {status}")
    return failed


def score(case, anchors: dict[str, list[dict]]) -> dict:
    """{score, band, text: {agrees, detectors}, cellar: agrees | None, votes, runs}."""
    cues = text_cues(case)
    text_ok = len(cues) >= TEXT_CUE_MIN
    cel = cellar_agrees(case, anchors)
    s = int(text_ok) + int(bool(cel))
    return {
        "score": s,
        "band": f"s{s}",
        "text": {"agrees": text_ok, "detectors": cues},
        "cellar": cel,
        "votes": sum((case.category_votes or {}).values()),
        "runs": len(case.runs or []),
    }


def family_line(sc: dict) -> str:
    """One readable line: which families agree."""
    parts = [
        f"detectors {'agree' if sc['text']['agrees'] else 'weak'} ({len(sc['text']['detectors'])})"
    ]
    if sc["cellar"] is not None:
        parts.append("Cellar agrees" if sc["cellar"] else "Cellar silent")
    return f"score {sc['score']} · " + " · ".join(parts)


# ------------------------------------------------------------------ anchors: built once per cards folder
def build_anchors(
    acts: list[str], source_dir: str | Path, facts_dir: str | Path, fetch: bool = False
) -> dict:
    """{CELEX: [statement, ...]} from the act's official text as one chunk; acts without facts are left out."""
    out = {}
    for celex in sorted(set(acts)):
        src = Path(source_dir) / f"{celex}.txt"
        facts = cached_facts(celex, facts_dir, fetch=fetch)
        if facts is None or not src.exists():
            continue
        stmts, _, _ = statements_for_act(
            celex, [(f"{celex}-full", src.read_text(encoding="utf-8"))], facts
        )
        out[celex] = [
            {k: s[k] for k in ("construct", "kind", "quote", "article") if k in s}
            for s in stmts
        ]
    return out


def load_anchors(folder: str | Path) -> dict[str, list[dict]]:
    p = Path(folder) / ANCHORS_FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Write cellar_anchors.json into a cards folder (T25, $0)."
    )
    ap.add_argument("cards_dir")
    ap.add_argument("--facts-dir", required=True)
    ap.add_argument(
        "--source", required=True, help="folder of <CELEX>.txt official texts"
    )
    ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    folder = Path(a.cards_dir)
    acts = [
        json.loads(x)["CELEX"]
        for x in (folder / "cases.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    anchors = build_anchors(acts, a.source, a.facts_dir, a.fetch)
    (folder / ANCHORS_FILE).write_text(
        json.dumps(anchors, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    n_statements = sum(len(v) for v in anchors.values())
    summary = json.dumps({"acts": len(anchors), "statements": n_statements})
    print(summary)  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
