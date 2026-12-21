"""T16 statement step, design (d): Cellar facts anchored to a verbatim sentence of the act -> ``eo_statements``.

    uv run python -m eurlex_ontology_generation.nonfit.statements <run> --facts-dir DIR [--out DIR] [--fetch]

Runs after the pipeline's final ontology (DECISIONS 2026-12-09: the pipeline makes the rules, statements come from
a separate step) and never edits the run's tables. It writes a side table ``<out>/statements.jsonl`` (default
``<run>/statements.jsonl``), one statement per line: chunk_id, CELEX and the catalog fields. ``scan.load_run``
merges it into each chunk's ``eo_statements`` in memory, so m3_credit and construct_eval see it, while the frozen
scorer and T19's post-pass read byte-identical rule tables.

Per act of the run:
1. Cellar facts: cached ``facts_<CELEX>.json`` in ``--facts-dir``; with ``--fetch`` a missing one is pulled from the
   public Cellar SPARQL endpoint (ontology_build.cellar_fetch) and cached. ``ontology_build.cellar.extract`` maps
   them to validity facts (entry into force, application, end of validity, with date) and amendment facts (amended
   act, location, fd_375 operation). The act-level ``replaces`` link, which extract() leaves out, is added as a
   whole-act replacement of the replaced act.
2. Anchor: each fact is tied to one enacting-terms sentence of the act's chunk texts. Validity: the kind's formula
   ("enter into force", "apply", "expire / until"), the Cellar date written in the sentence when it is written
   anywhere, else a sentence about this act ("This Regulation ..."); a sentence that writes another calendar date is
   never an anchor. Amendment: an amending formula ("is replaced by", "is inserted", "is repealed", "is amended as
   follows") and the amended act's number ("2010/413", "No 669/2009") in the sentence, or the amended location
   ("Article 26a", "Annex II") in it with the act named elsewhere in the enacting terms.
3. A fact with no anchor, or with several equally good sentences, is not written as a statement: it goes to
   ``<out>/nonfit_statements.jsonl`` (grounding rule, DECISIONS 2026-12-05), as do the facts no approved term holds.

Fields follow the catalog (nonfit/catalog.py CONSTRUCTS). ``date`` is filled only when the quote writes the calendar
date, else '' with ``date_expression`` (the words that fix it); the date Cellar gives is kept in ``cellar_date``,
so relative dates ("the twentieth day following ... publication") come out computed. The amendment ``kind`` is the
operation the quote's own formula names, because the act text is ground truth; Cellar's code is kept in
``cellar_operation`` and differences are counted. Facts anchored to the same sentence with the same kind and
amended act become one statement (one amending instruction). ``source`` is ``cellar``.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

from ..ontology_build.cellar import date_words, extract
from ..ontology_build.cellar_fetch import cached_facts
from .detectors import _CUE_RX, body_offsets
from .record import NonFitRecord, article_at, norm, sentences, write_jsonl
from .scan import load_run

SOURCE = "cellar"
DETECTOR = "cellar-statements"
# acts before this year are also cited with a two-digit year ("98/34")
SHORT_NUMBER_FROM = 2000
MIN_SENTENCE = 15  # shorter "sentences" are headings or fragments, never an anchor
P_REPLACES = "cdm:resource_legal_replaces_resource_legal"
KIND_OF = {
    "entryIntoForce": "entry_into_force",
    "application": "application",
    "endOfValidity": "end_of_validity",
}
VALIDITY_RX = {
    "entryIntoForce": re.compile(
        r"\benter(?:s|ed)? into force\b|\bentry into force\b", re.I
    ),
    "application": re.compile(r"\bappl(?:y|ies)\b|\bapplicable\b", re.I),
    "endOfValidity": re.compile(
        r"\bexpire|\buntil\b|\bcease|\bvalid (?:until|for)\b|\bno longer\b", re.I
    ),
}
CAL_DATE = re.compile(
    r"\b(\d{1,2}) (January|February|March|April|May|June|July|August|September|October|November|"
    r"December) ((?:19|20)\d\d)\b"
)
# The detectors' amending formulas (shared, measured in P0: left unchanged) plus a bare "is replaced" ("Framework
# Decision 2001/413/JHA is replaced with regard to ..."), safe here because the sentence must also name the act.
AMEND_RX = _CUE_RX["amendment"] + [
    re.compile(r"\b(?:is|are) (?:hereby )?replaced\b", re.I)
]
# The quote's own formula -> catalog kind; same words as construct_eval.KIND_WORDS, most specific first.
TEXT_OP = [
    ("repeal", re.compile(r"\brepealed\b", re.I)),
    ("deletion", re.compile(r"\bdeleted\b", re.I)),
    ("replacement", re.compile(r"\breplaced\b|\bsubstituted\b", re.I)),
    ("addition", re.compile(r"\binserted\b|\badded\b", re.I)),
    ("amendment", re.compile(r"\bamended\b", re.I)),
]
OP_KIND = {
    "R": "replacement",
    "J": "addition",
    "A": "repeal",
    "DEL": "deletion",
    "M": "amendment",
}
LOCATION_WORD = re.compile(
    r"\b(?:Article|Articles|Annex|Annexes|point|points|paragraph|paragraphs)\b", re.I
)


# ------------------------------------------------------------------------------------------------ helpers
def act_mention(celex: str) -> re.Pattern | None:
    """How an act's number is written in another act: '2010/413/CFSP', 'No 669/2009', '2011/65/EU', and before
    2000 with a two-digit year: 'Directive 94/62/EC', 'Regulation (EC) No 88/97'."""
    m = re.fullmatch(r"3(\d{4})[A-Z]{1,2}(\d{4})", celex or "")
    if not m:
        return None
    year, num = m.group(1), str(int(m.group(2)))
    forms = [rf"{year}/{num}", rf"{num}/{year}"]
    if int(year) < SHORT_NUMBER_FROM:
        forms += [rf"{year[2:]}/{num}", rf"{num}/{year[2:]}"]
    return re.compile(r"(?<![\d/])(?:" + "|".join(forms) + r")(?!\d)")


HEADING = re.compile(r"\bArticle\s+\d+[a-z]?\b")
VERB = re.compile(r"\b(?:shall|may|must|is|are)\b")
THIS_START = re.compile(r"\b(?:This|It|They)\b")
ACT_PHRASE = re.compile(
    r"(?:(?:Commission|Council|Implementing|Delegated|Framework) )*"
    r"(?:Regulation|Directive|Decision|Joint Action)\b"
)


def trim_heading(text: str, start: int) -> str:
    """Article headings are glued to the first sentence in the chunk text ('Article 16 Repeal Implementing
    Regulation ... is repealed.'), sometimes behind quoted inserted text the splitter could not cut off ("... shall
    report.' Article 2 Repeal ..."): cut what comes before ``start`` when it holds an article heading with no verb
    between that heading and ``start``."""
    pre = text[:start]
    heads = list(HEADING.finditer(pre)) if start > 0 else []
    if heads and not VERB.search(pre[heads[-1].end() :]):
        return text[start:].strip()
    return text


def location_rx(key: tuple[str, str]) -> re.Pattern | None:
    unit, n = key
    if unit == "Art" and n:
        return re.compile(rf"\bArticle\s+{re.escape(n)}\b", re.I)
    if unit == "Annex" and n:
        return re.compile(rf"\bAnnex\s+{re.escape(n)}\b", re.I)
    return None


def text_kind(sentence: str) -> str:
    return next((k for k, rx in TEXT_OP if rx.search(sentence)), "")


def other_date(sentence: str, date: str) -> bool:
    """The sentence writes a calendar date that is not ``date``."""
    want = date_words(date) if date else ""
    return any(m.group(0) != want for m in CAL_DATE.finditer(sentence))


def date_expression(sentence: str, rx: re.Pattern) -> str:
    m = rx.search(sentence)
    return sentence[m.end() :].strip(" .;:,") if m else ""


class ActText:
    """An act's enacting-terms sentences across its chunks, each kept once, in reading order, with the first chunk
    that holds it. Window chunks overlap and cut sentences at their edges: a sentence whose text lies inside a
    longer kept one is the same sentence cut short, and is dropped."""

    def __init__(self, chunks: list[tuple[str, str]]):
        body = body_offsets(chunks)
        sents, seen = [], set()
        for cid, text in chunks:
            for start, s in sentences(text or ""):
                if start < body[cid] or len(s) < MIN_SENTENCE:
                    continue
                k = norm(s)
                if k in seen:
                    continue
                seen.add(k)
                sents.append(
                    {
                        "chunk_id": cid,
                        "text": s,
                        "article": article_at(text, start),
                        "n": k,
                    }
                )
        kept: list[dict] = []
        for x in sorted(sents, key=lambda x: -len(x["n"])):
            if not any(x["n"] in k["n"] for k in kept):
                kept.append(x)
        order = {id(x): i for i, x in enumerate(sents)}
        self.sents = sorted(kept, key=lambda x: order[id(x)])
        self.body = " ".join(x["text"] for x in self.sents)


# ------------------------------------------------------------------------------------------------ anchoring
VERB_FORMULA = {
    "entryIntoForce": re.compile(r"\bshall enter into force\b", re.I),
    "application": re.compile(r"\bshall apply\b|\bshall be applicable\b", re.I),
    "endOfValidity": re.compile(r"\bshall (?:expire|cease)\b", re.I),
}
THIS_ACT_START = re.compile(r"^(?:This (?:Regulation|Decision|Directive)|It|They)\b")


def _pick(scored: list[tuple[int, dict]], none_why: str) -> tuple[dict | None, str]:
    if not scored:
        return None, none_why
    top = max(sc for sc, _ in scored)
    best = [s for sc, s in scored if sc == top]
    if len({norm(s["text"]) for s in best}) > 1:
        return None, f"{len(best)} sentences fit equally well"
    return best[0], ""


def anchor_validity(f: dict, act: ActText) -> tuple[dict | None, str]:
    """Sentences with the kind's formula and no other calendar date. If one writes the Cellar date, only those;
    else (relative or no date) only sentences about this act ('This Regulation shall ...', 'It shall ...').
    Ties are broken by the act's own verb formula and Cellar's article; a tie that remains is no anchor."""
    rx, d = VALIDITY_RX[f["kind"]], f["date"]
    cands = []
    for s in act.sents:
        if not rx.search(s["text"]) or other_date(s["text"], d):
            continue
        m = THIS_START.search(s["text"])
        t = trim_heading(s["text"], m.start()) if m else s["text"]
        cands.append({**s, "text": t})
    written = [s for s in cands if d and date_words(d) in s["text"]]
    if written:
        cands = written
    elif f["kind"] == "endOfValidity":
        return None, "no sentence writes the end-of-validity date"
    else:
        cands = [s for s in cands if THIS_ACT_START.search(s["text"])]
    art = (f.get("article") or "").split(".")[0]
    scored = [
        (
            bool(VERB_FORMULA[f["kind"]].search(s["text"]))
            + (bool(art) and s["article"] == art),
            s,
        )
        for s in cands
    ]
    return _pick(
        scored,
        f"no enacting-terms sentence with the {KIND_OF[f['kind']]} formula for this act",
    )


def anchor_amendment(f: dict, act: ActText) -> tuple[dict | None, str]:
    """Sentences with an amending formula that name the amended act (whole-act facts: and no location before the
    act's name), or name the amended location with the act named elsewhere in the enacting terms. Ties are broken
    by naming the act in the sentence, then by the formula matching Cellar's operation."""
    tgt = act_mention(f["target"])
    if tgt is None:
        return None, f"amended act {f['target']} has no number to look for"
    named_in_body = bool(tgt.search(act.body))
    loc = location_rx(tuple(f["key"]))
    whole = tuple(f["key"]) == ("Act", "")
    want = OP_KIND.get(f["op"], "")
    scored = []
    for s in act.sents:
        t = s["text"]
        if not any(r.search(t) for r in AMEND_RX):
            continue
        m = tgt.search(t)
        if whole:
            if not m:
                continue
            cue = min(c.start() for r in AMEND_RX for c in [r.search(t)] if c)
            # the mention that is the subject, not one in the article heading
            m = ([x for x in tgt.finditer(t) if x.start() < cue] or [m])[-1]
            ph = list(ACT_PHRASE.finditer(t[: m.start()]))
            t = trim_heading(t, ph[-1].start()) if ph else t
            m = tgt.search(t)
            if LOCATION_WORD.search(t[: m.start()]):
                continue
            score = 2
        else:
            lm = loc.search(t) if loc else None
            if not lm or not (m or named_in_body):
                continue
            t = trim_heading(t, lm.start())
            score = 1 + bool(tgt.search(t))
        scored.append((2 * score + (text_kind(t) == want), {**s, "text": t}))
    return _pick(
        scored,
        f"no amending sentence names {f['target']}"
        if whole or not named_in_body
        else f"no amending sentence names {f['location']}",
    )


# ------------------------------------------------------------------------------------------------ the step
def facts_of(facts: dict) -> tuple[list[dict], list[dict]]:
    """extract() plus the act-level 'replaces' link as a whole-act replacement (when no fact covers that act)."""
    mapped, unmapped = extract(facts)
    covered = {f["target"] for f in mapped if f["fact"] == "amendment"}
    for d in facts.get("direct", []):
        if (
            d["p"] == P_REPLACES
            and d["o"] not in covered
            and re.fullmatch(r"3\d{4}[A-Z]{1,2}\d{4}", d["o"] or "")
        ):
            mapped.append(
                {
                    "celex": facts["celex"],
                    "prop": P_REPLACES,
                    "fact": "amendment",
                    "target": d["o"],
                    "op": "R",
                    "raw_location": "",
                    "location": "whole act",
                    "key": ("Act", ""),
                    "modifying": "",
                    "date": "",
                    "end": "",
                }
            )
    return mapped, unmapped


def statements_for_act(
    celex: str, chunks: list[tuple[str, str]], facts: dict, run: str = ""
) -> tuple[list[dict], list[NonFitRecord], dict]:
    act = ActText(chunks)
    mapped, unmapped = facts_of(facts)
    out: dict[tuple, dict] = {}
    nonfit: list[NonFitRecord] = []
    st = collections.Counter(facts=len(mapped), no_term=len(unmapped))
    for f in mapped:
        validity = f["fact"] == "validity"
        s, why = anchor_validity(f, act) if validity else anchor_amendment(f, act)
        if s is None:
            st["unanchored"] += 1
            what = (
                f"{KIND_OF[f['kind']]} {f['date']}"
                if validity
                else f"{OP_KIND.get(f['op'], f['op'])} of {f['target']} {f['location']}"
            )
            nonfit.append(
                NonFitRecord(
                    run=run,
                    CELEX=celex,
                    chunk_id="",
                    category=f["fact"],
                    detector=f"{DETECTOR}:unanchored",
                    quote="",
                    anchored=False,
                    article=f.get("article", ""),
                    why=f"Cellar fact not tied to a sentence of the act: {why}.",
                    text=f"{f['prop']}: {what}",
                )
            )
            continue
        st["anchored"] += 1
        q = s["text"]
        if validity:
            written = bool(f["date"]) and date_words(f["date"]) in q
            stmt = {
                "construct": "validity",
                "kind": KIND_OF[f["kind"]],
                "applies_to": "act",
                "date": f["date"] if written else "",
                "date_expression": ""
                if written
                else date_expression(q, VALIDITY_RX[f["kind"]]),
                "location": f.get("article", ""),
                "cellar_date": f["date"],
            }
            key = (s["chunk_id"], norm(q), "validity", stmt["kind"], "")
        else:
            kind = text_kind(q) or OP_KIND.get(f["op"], "")
            if not kind:
                st["unanchored"] += 1
                nonfit.append(
                    NonFitRecord(
                        run=run,
                        CELEX=celex,
                        chunk_id=s["chunk_id"],
                        category="amendment",
                        detector=f"{DETECTOR}:no-kind",
                        quote=q,
                        anchored=True,
                        article=s["article"],
                        why=f"Cellar operation {f['op']!r} is not an approved kind and the sentence "
                        "names no operation.",
                        text=f"{f['prop']}: {f['target']} {f['location']}",
                    )
                )
                continue
            st["op_differs"] += OP_KIND.get(f["op"]) != kind
            stmt = {
                "construct": "amendment",
                "kind": kind,
                "applies_to": f["target"],
                "location": f["location"],
                "date": "",
                "cellar_date": f["date"],
                "cellar_operation": f["op"],
            }
            key = (s["chunk_id"], norm(q), "amendment", kind, f["target"])
        if key in out:  # same instruction: merge locations and Cellar codes
            prev = out[key]
            for k in ("location", "cellar_operation", "cellar_date"):
                vals = [
                    v for v in (prev.get(k, "").split("; ") + [stmt.get(k, "")]) if v
                ]
                prev[k] = "; ".join(dict.fromkeys(vals))
            continue
        out[key] = {
            "chunk_id": s["chunk_id"],
            "CELEX": celex,
            **stmt,
            "quote": q,
            "article": s["article"],
            "source": SOURCE,
            "cellar_property": f["prop"],
        }
    for u in unmapped:
        nonfit.append(
            NonFitRecord(
                run=run,
                CELEX=celex,
                chunk_id="",
                category=u["category"],
                detector="cellar-l2:no-term",
                quote="",
                anchored=False,
                article=u.get("article", ""),
                why=u["why"],
                text=f"{u['prop']} = {u.get('value') or u.get('date', '')}",
                suggested_term=u.get("suggested", ""),
            )
        )
    st["statements"] = len(out)
    return list(out.values()), nonfit, dict(st)


def run_step(
    run: str,
    facts_dir: str | Path,
    out: str | Path | None = None,
    fetch: bool = False,
    name: str = "",
) -> dict:
    df = load_run(run, read_side_table=False)
    out = Path(out or run)
    stmts, nonfit, stats = [], [], {}
    for celex, g in df.groupby("CELEX", sort=True):
        facts = cached_facts(celex, facts_dir, fetch=fetch)
        if facts is None:
            stats[celex] = {"skipped": "no cached Cellar facts (run with --fetch)"}
            continue
        s, n, st = statements_for_act(
            celex, list(zip(g.chunk_id, g.text)), facts, run=name
        )
        stmts += s
        nonfit += n
        stats[celex] = st
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "statements.jsonl", "w", encoding="utf-8") as fh:
        for s in stmts:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    write_jsonl(nonfit, out / "nonfit_statements.jsonl")
    tot = collections.Counter()
    for st in stats.values():
        tot.update({k: v for k, v in st.items() if isinstance(v, int)})
    summary = {
        "run": str(run),
        "acts": len(stats),
        "total": dict(tot),
        "by_construct": dict(collections.Counter(s["construct"] for s in stmts)),
        "per_act": stats,
    }
    (out / "statements_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run")
    ap.add_argument("--facts-dir", required=True, help="cache of facts_<CELEX>.json")
    ap.add_argument(
        "--out",
        default=None,
        help="folder for statements.jsonl (default: the run folder)",
    )
    ap.add_argument(
        "--fetch",
        action="store_true",
        help="pull missing acts from the public Cellar endpoint",
    )
    ap.add_argument("--name", default="", help="run name written into non-fit records")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    s = run_step(a.run, a.facts_dir, a.out, a.fetch, a.name)
    shown = {k: s[k] for k in ("acts", "total", "by_construct")}
    print(json.dumps(shown, indent=1))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
