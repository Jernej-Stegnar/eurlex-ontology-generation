"""Statements from the act text itself (BACKLOG item 23; switch ``statements.from_text``, off by default).

The statement step (nonfit/statements.py) writes one statement per Cellar fact. Cellar has no fact for most
amending operations below article level and for dates that are not the act's own (a licence "valid until ..."),
and the locked check missed M3 on exactly such rows. This source reads the enacting-terms sentences of the act
(statements.ActText) and writes:

- one amendment statement per sentence with an amending formula and an operation ("is replaced by", "is inserted",
  "are added", "is deleted", "is repealed"), including each numbered point under an "is amended as follows:"
  chapeau (the chapeau itself names no operation and gives none); the amended act is the one the sentence or its
  chapeau names, as a CELEX id when its number is written ("Regulation (EU) No 1303/2013" -> 32013R1303);
- one validity statement per dated formula: "shall enter into force", "shall apply", "shall expire / cease to
  apply", "valid / applicable until"; the date when the sentence writes it, otherwise the wording that fixes it
  (entry into force and application only).

Every statement's quote is the sentence, verbatim; ``source`` is "text". A sentence a Cellar statement already
holds gets none. No LLM call. Plan: Claude/results/research/t16-text-statements-plan-2026-12-21.md.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

from .construct_eval import MONTHS
from .record import norm
from .scan import load_run
from .statements import AMEND_RX, CAL_DATE, ActText, text_kind, trim_heading

SOURCE = "text"
CHAPEAU = re.compile(r"\b(?:is|are) (?:hereby )?amended as follows\s*:?\s*$", re.I)
POINT_START = re.compile(r"^\(?(?:\d+[a-z]?|[a-z]{1,3})\)\s")
VALIDITY_TEXT = [
    ("entry_into_force", re.compile(r"\bshall enter into force\b", re.I)),
    ("application", re.compile(r"\bshall (?:apply|be applicable)\b", re.I)),
    (
        "end_of_validity",
        re.compile(
            r"\bshall (?:expire|cease to (?:apply|have effect|be in force))\b"
            r"|\b(?:apply|applicable|in force) until\b|\bvalid\b[^.;]{0,60}?\buntil\b",
            re.I,
        ),
    ),
]
DATE_NEAR = 60  # the date must follow its formula within this many characters (tables glue unrelated dates)
# longer "sentences" are run-together tables or lists, not one provision
MAX_SENTENCE = 500
SUBJECT = re.compile(r"\b(?:This (?:Regulation|Decision|Directive)|It|They)\b")
EXPRESSION = re.compile(
    r"\bday\b|\bdate of\b|\bpublication\b|\bnotification\b|\badoption\b", re.I
)
LOCATION = re.compile(
    r"\b(Article \d+[a-z]*(?:\(\d+[a-z]?\))*(?:,? point \([a-z0-9]+\))?|Annex [IVXLC]+[a-z]?)\b"
)
HEADING_START = re.compile(r"^\s*Article \d+[a-z]?\s+(?=[A-Z])")
TYPE_LETTER = {"regulation": "R", "directive": "L", "decision": "D"}
ACT_NUMBER = re.compile(
    r"\b(Regulation|Directive|Decision)\s+(?:\((?:EU|EC|EEC|Euratom|CFSP)\)\s+)?(?:No\s+)?"
    r"(\d{1,4})/(\d{1,4})(?:/(?:EC|EU|EEC|CFSP|JHA))?\b",
    re.I,
)
SHORT_YEAR_FROM = 1950  # a two-digit year from 50 on is 19xx, below it 20xx
YEAR_DIGITS, SHORT_YEAR_DIGITS = 4, 2


def _year4(y: str) -> int:
    n = int(y)
    if len(y) == YEAR_DIGITS:
        return n
    return 1900 + n if 1900 + n >= SHORT_YEAR_FROM else 2000 + n


def _year_first(a: str, b: str) -> bool:
    """'2010/413' and '94/62' write the year first; '1303/2013' writes it second."""
    return len(a) == YEAR_DIGITS or (
        len(a) == SHORT_YEAR_DIGITS and len(b) != YEAR_DIGITS
    )


def celex_of(text: str) -> str:
    """CELEX of the first act whose number the text writes; '' when none can be read.

    Regulations before 2015 write 'No <number>/<year>'; Directives and Decisions, and acts from 2015 on, write
    '<year>/<number>'."""
    for m in ACT_NUMBER.finditer(text):
        typ, a, b = m.group(1).lower(), m.group(2), m.group(3)
        no = "No" in text[m.start() : m.end()]
        if typ == "regulation" and no:
            year, num = _year4(b), int(a)
        elif _year_first(a, b):
            year, num = _year4(a), int(b)
        else:
            year, num = _year4(b), int(a)
        return f"3{year}{TYPE_LETTER[typ]}{num:04d}"
    return ""


def iso_date(m: re.Match) -> str:
    day, month, year = int(m.group(1)), m.group(2).lower(), int(m.group(3))
    return f"{year:04d}-{MONTHS.index(month) + 1:02d}-{day:02d}"


def location_of(text: str) -> str:
    """The first article or annex the sentence names, after an article heading glued to its start ('Article 2
    Annex II to Regulation ...' -> 'Annex II'; 'Article 26a of Decision ...' keeps 'Art. 26a')."""
    m = LOCATION.search(HEADING_START.sub("", text, count=1))
    return re.sub(r"^Article ", "Art. ", m.group(1)) if m else ""


def _amendment(sent: dict, chapeau: tuple[str, str]) -> dict | None:
    """``chapeau``: (amended act, location) of the last sentence that is not a numbered point. An operation with
    no article or annex, in its own words or its chapeau's, is not written (the shapes need the location)."""
    text = sent["text"]
    if CHAPEAU.search(text) or not any(rx.search(text) for rx in AMEND_RX):
        return None
    kind = text_kind(text)
    location = location_of(text) or chapeau[1]
    if not kind or not location:
        return None
    return {
        "construct": "amendment",
        "kind": kind,
        "applies_to": celex_of(text) or chapeau[0],
        "location": location,
        "date": "",
    }


def _validity(sent: dict) -> list[dict]:
    text, out = sent["text"], []
    for kind, rx in VALIDITY_TEXT:
        m = rx.search(text)
        if not m:
            continue
        d = CAL_DATE.search(text, m.start())
        if d and d.start() - m.end() > DATE_NEAR:
            d = None
        if d:
            out.append(
                {
                    "construct": "validity",
                    "kind": kind,
                    "date": iso_date(d),
                    "date_expression": "",
                }
            )
            continue
        expr = text[m.end() :].strip(" .;:,")
        if kind != "end_of_validity" and EXPRESSION.search(expr):
            out.append(
                {
                    "construct": "validity",
                    "kind": kind,
                    "date": "",
                    "date_expression": expr,
                }
            )
    for s in out:
        s.update(
            applies_to="act" if re.match(r"(?:This|It|They)\b", text) else "provision",
            location="",
        )
    return out


def text_statements(
    celex: str, chunks: list[tuple[str, str]], taken: set[str]
) -> list[dict]:
    """Statements of one act from its enacting terms; ``taken`` holds the normalised quotes Cellar statements
    already use (no second statement for them)."""
    act = ActText(chunks)
    out, seen, chapeau = [], set(), ("", "")
    for raw in act.sents:
        sent, text = raw, raw["text"]
        if not POINT_START.match(text):
            chapeau = (celex_of(text) or chapeau[0], location_of(text))
        if len(text) > MAX_SENTENCE:
            continue
        subject = SUBJECT.search(text)
        if subject:  # 'Article 3 Entry into force This Regulation shall ...' -> the sentence itself
            text = trim_heading(text, subject.start())
            sent = {**sent, "text": text}
        q = norm(text)
        if any(t and (t in q or q in t) for t in taken):
            continue
        found = _validity(sent)
        a = _amendment(sent, chapeau)
        if a and a["applies_to"] != celex:
            found.append(a)
        for st in found:
            key = (q, st["construct"], st["kind"])
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    "chunk_id": sent["chunk_id"],
                    "CELEX": celex,
                    **st,
                    "quote": text,
                    "article": sent["article"],
                    "source": SOURCE,
                }
            )
    return out


def append_text_statements(run: str | Path, out: str | Path) -> dict:
    """Add the text statements of every act of ``run`` to ``<out>/statements.jsonl`` (written by the Cellar
    step), after the Cellar ones, and record their count in ``statements_summary.json``."""
    out = Path(out)
    path = out / "statements.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    taken: dict[str, set[str]] = collections.defaultdict(set)
    for line in lines:
        s = json.loads(line)
        taken[s["CELEX"]].add(norm(s["quote"]))
    df = load_run(str(run), read_side_table=False)
    new = []
    for celex, g in df.groupby("CELEX", sort=True):
        new += text_statements(celex, list(zip(g.chunk_id, g.text)), taken[celex])
    with path.open("a", encoding="utf-8") as fh:
        for s in new:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    counts = dict(collections.Counter(f"{s['construct']}/{s['kind']}" for s in new))
    summary_path = out / "statements_summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {}
    )
    summary["from_text"] = {"statements": len(new), "by_kind": counts}
    summary_path.write_text(
        json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return summary["from_text"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run")
    ap.add_argument(
        "--out", default=None, help="folder holding the Cellar step's statements.jsonl"
    )
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(append_text_statements(a.run, a.out or a.run), indent=1))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
