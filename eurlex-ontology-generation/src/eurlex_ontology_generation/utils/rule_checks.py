"""Deterministic checks of an element against the sentence it rests on.

Pure functions: they read a rule or a class and its text, and return issues
`{"code", "detail"}`; nothing is modified. Used offline by scripts/batch_report.py.

  quote_*               the quote is not a full sentence of the text
      quote_missing       there is no quote
      quote_header        the quote is a section header ("Article 4(4)-(5)")
      quote_not_in_text   the quote cannot be found in the chunk
      quote_fragment      the quote starts or ends inside a sentence
  entity_not_in_quote   the name of the party, asset or class is not in the quote
  modal_mismatch        the modal verb points to another rule kind
                        (shall -> duty, may -> permission, shall not -> prohibition)
  modal_ambiguous       the sentence has modals of several kinds and the action does
                        not tell which one applies
  no_modal              the sentence states no duty, permission or prohibition
  operator_mismatch     the operator of a time constraint contradicts the wording
  party_is_asset        party and asset are the same entity
  asset_is_party        the asset is typed Party
  passive_agent         "shall be V-ed by X", but the party is not X
"""
from __future__ import annotations

import re
from typing import Any

from .deontic import DEFINITIONAL, FORMAL, KIND_OF_CUE
from .entity_linking import load_gazetteer
from .ontology_cleanup import IRREGULAR_VERB_FORMS
from .ontology_merge_common.entity_resolution import (
    ALIAS_DISPLAY,
    ALIAS_GROUPS,
    group_key,
)
from .provenance import _body_start, _stems, evidence_of, locate_quote, sentence_spans
from .vocabulary import parse_date, split_identifier

QUOTE_CODES = ("quote_missing", "quote_header", "quote_not_in_text", "quote_fragment")
CHECK_CODES = (*QUOTE_CODES, "entity_not_in_quote", "modal_mismatch", "modal_ambiguous", "no_modal",
               "operator_mismatch", "party_is_asset", "asset_is_party", "passive_agent")
TIME_OPERANDS = {"dateTime", "elapsedTime", "timeInterval"}
MIN_NAME_SHARE = 0.5

# "Article 3", "2.", "(a)" in front of a sentence: numbering, not content
_NUMBERING = re.compile(r"^(?:(?:Article\s*\d+[a-z]?|\d{1,2}\.|\(\w{1,4}\))\s*)+")
_HEADER_ONLY = re.compile(
    r"^§?\s*(?:(?:Article|Recital)s?\s*[\d(][\w()–\-]*(?:[,–\-\s]+|$))+$", re.I)
_TRAILING = " \t\n.;:,"


def _issue(code: str, detail: str) -> dict:
    return {"code": code, "detail": detail}


# ---------------------------------------------------------------- sentences
def full_sentence_spans(text: str) -> list[tuple[int, int]]:
    """Sentences up to the full stop: list points stay with the sentence that introduces
    them ("... shall: (a) ...; (b) ..."); bare numbering ("2.") is not a sentence."""
    out: list[tuple[int, int]] = []
    open_sentence = False
    for a, b in sentence_spans(text or ""):
        if re.fullmatch(r"(?:Article\s*\d+[a-z]?\s*)?(?:\d{1,2}\.)?", text[a:b].strip()):
            continue
        if open_sentence:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
        open_sentence = text[a:b].rstrip().endswith((";", ":"))
    return out


def sentence_of(quote: Any, text: str | None) -> str:
    """The full sentence(s) of `text` the quote lies in; the quote itself if not found."""
    q = str(quote or "")
    hit = locate_quote(q, text) if text else None
    if not hit or not text:
        return q
    spans = [(a, b) for a, b in full_sentence_spans(text) if a < hit[1] and b > hit[0]]
    return text[spans[0][0]:spans[-1][1]] if spans else q


def quote_issue(quote: Any, text: str | None = None) -> dict | None:  # noqa: PLR0911
    q = str(quote or "").strip()
    if not q:
        return _issue("quote_missing", "no quote")
    if _HEADER_ONLY.match(q):
        return _issue("quote_header", q)
    if not text:
        body = _NUMBERING.sub("", q)
        if not body[:1].isupper() or not q.endswith("."):
            return _issue("quote_fragment", "does not read as a full sentence")
        return None
    hit = locate_quote(q, text)
    if not hit or hit[2] == "fuzzy":
        return _issue("quote_not_in_text", q[:120])
    a, b = hit[0], hit[1]
    if b <= _body_start(text):
        return _issue("quote_header", q)
    spans = [s for s in full_sentence_spans(text) if s[0] < b and s[1] > a]
    if not spans:
        return _issue("quote_header", q)
    if _NUMBERING.sub("", text[spans[0][0]:a] + " ").strip():
        return _issue("quote_fragment", "starts inside a sentence")
    if text[b:spans[-1][1]].strip(_TRAILING):
        cut = text[b - 1].isalnum() and text[b].isalnum()
        return _issue("quote_fragment", "cut inside a word" if cut else "ends inside a sentence")
    return None


# -------------------------------------------------------------------- names
def _surface_forms(name: str) -> list[str]:
    """Known spellings of an entity: its aliases in the merge table and the gazetteer."""
    display = ALIAS_DISPLAY.get(group_key("class", name))
    entry = load_gazetteer().lookup(display or name)
    forms = [display] if display else []
    forms += ALIAS_GROUPS.get(display or "", [])
    if entry:
        forms += [entry.name, *load_gazetteer().surface_forms.get(entry.name, [])]
    return [" ".join(re.split(r"[_\s]+", f)) for f in forms]


def name_in_quote(name: Any, quote: Any) -> bool:
    """The entity is named in the quote: by a known alias, or by at least half of the
    content words of its name (compared on their stem)."""
    name, q = str(name or ""), str(quote or "").replace("’", "'")
    if not name or not q:
        return False
    for form in _surface_forms(name):
        flags = 0 if form.isupper() else re.I
        if re.search(rf"(?<!\w){re.escape(form)}(?!\w)", q, flags):
            return True
    stems = _stems(" ".join(split_identifier(name)))     # "EUParliament" -> "eu parliament"
    if not stems:    # acronyms and very short names: the name itself, same case
        return re.search(rf"(?<!\w){re.escape(name.replace('_', ' '))}(?!\w)", q) is not None
    low = q.lower()
    found = sum(1 for s in stems if re.search(rf"\b{re.escape(s)}", low))
    return found / len(stems) >= MIN_NAME_SHARE


# ------------------------------------------------------------------- modals
def modal_cues(sentence: str) -> list[tuple[int, str, str]]:
    """(position, rule kind, cue) of every modal of the sentence. Formal clauses
    ("shall enter into force") and the month of May are not modals."""
    s = FORMAL.sub(lambda m: " " * len(m.group(0)), sentence)
    cues: list[tuple[int, str, str]] = []
    taken: list[tuple[int, int]] = []
    for kind, pattern in KIND_OF_CUE:
        for m in pattern.finditer(s):
            month = m.group(0) == "May" and (re.search(r"\d\s$", s[:m.start()]) or re.match(r"\s\d{4}", s[m.end():]))
            if month or any(m.start() < e and m.end() > b for b, e in taken):
                continue
            taken.append((m.start(), m.end()))
            cues.append((m.start(), kind, m.group(0).lower()))
    return sorted(cues)


def _verb_pattern(rule: dict) -> re.Pattern | None:
    words = [w for w in re.split(r"[_\W]+", str(rule.get("action_label") or rule.get("action") or "").lower()) if w]
    if not words:
        return None
    verb = words[0]
    stem = verb if len(verb) <= 4 else verb[: max(4, len(verb) - 2)]  # noqa: PLR2004
    forms = "|".join(re.escape(f) for f in IRREGULAR_VERB_FORMS.get(verb, ()))
    return re.compile(rf"\b{re.escape(stem)}" + (rf"|\b(?:{forms})\b" if forms else ""), re.I)


def expected_kind(rule: dict, sentence: str) -> tuple[str | None, str]:
    """(rule kind the sentence states for the action, cue). The kind is None when it
    cannot be told: cue 'none' (no modal) or 'ambiguous'."""
    if DEFINITIONAL.search(sentence):
        return None, "none"
    cues = modal_cues(sentence)
    if not cues:
        return None, "none"
    if len({k for _, k, _ in cues}) == 1:
        return cues[0][1], cues[0][2]
    verb = _verb_pattern(rule)
    best = None
    for m in verb.finditer(sentence) if verb else ():
        before = [c for c in cues if c[0] < m.start()]
        if before and (best is None or m.start() - before[-1][0] < best[0]):
            best = (m.start() - before[-1][0], before[-1])
    return (best[1][1], best[1][2]) if best else (None, "ambiguous")


def modal_issue(kind: str, rule: dict, sentence: str) -> dict | None:
    expected, cue = expected_kind(rule, sentence)
    if cue == "none":
        return _issue("no_modal", "the sentence states no rule")
    if expected is None:
        return _issue("modal_ambiguous", "modals of several kinds")
    if expected != kind:
        return _issue("modal_mismatch", f"'{cue}' -> {expected}, recorded in {kind}")
    return None


# ---------------------------------------------------------------- deadlines
# (cue, operator); negated cues first, so that "not later than" is not read as "later than"
_TIME_CUES: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"\b(?:no|not)\b[^.;]{0,60}?\b(?:earlier|sooner|less)\s+than\b", re.I), "gteq"),
    (re.compile(r"\b(?:no|not)\s+(?:later|more|longer)\s+than\b|\bnot\s+exceed(?:ing)?\b"
                r"|\b(?:by|before|until|within|up\s+to|at\s+most|maximum\s+of)\b", re.I), "lteq"),
    (re.compile(r"\b(?:from|as\s+of|as\s+from|at\s+least|minimum\s+of|starting|after)\b", re.I), "gteq"),
)
MAX_CUE_DISTANCE = 25


def expected_operator(value: Any, sentence: str) -> tuple[str | None, str]:
    """(operator, cue) that the words in front of a time value state, (None, '') if none."""
    v = str(value or "").strip()
    i = sentence.lower().find(v.lower()) if v else -1
    end = i + len(v)
    if i < 0:
        iso = parse_date(v)
        for m in re.finditer(r"\d{1,2}\s+[A-Z][a-z]+\s+\d{4}", sentence) if iso else ():
            if parse_date(m.group(0)) == iso:
                i, end = m.start(), m.end()
                break
    if i < 0:
        return None, ""
    if re.match(r"\s*at\s+the\s+latest\b", sentence[end:], re.I):
        return "lteq", "at the latest"
    # nearest cue that ends right in front of the value; the negated reading wins a tie
    best: tuple[int, int, str, str] | None = None
    for rank, (pattern, operator) in enumerate(_TIME_CUES):
        for m in pattern.finditer(sentence[:i]):
            gap = i - m.end()
            if gap <= MAX_CUE_DISTANCE and (best is None or (gap, rank) < best[:2]):
                best = (gap, rank, operator, m.group(0).lower())
    return (best[2], best[3]) if best else (None, "")


def operator_issues(kind: str, rule: dict, sentence: str) -> list[dict]:
    """Operators of time constraints against the wording. A prohibition can state the
    complement: 'shall not take place earlier than X' forbids the action while < X."""
    complement = {"gteq": {"lt", "lteq"}, "lteq": {"gt", "gteq"}}
    out = []
    for c in rule.get("constraints") or []:
        if not isinstance(c, dict) or c.get("left_operand") not in TIME_OPERANDS:
            continue
        expected, cue = expected_operator(c.get("right_operand"), sentence)
        if expected is None:
            continue
        allowed = {expected, {"lteq": "lt", "gteq": "gt"}[expected]}
        if kind == "prohibitions" and re.match(r"(?:no|not)\b", cue):
            allowed = complement[expected]
        if c.get("operator") not in allowed:
            out.append(_issue("operator_mismatch", f"'{cue} {c.get('right_operand')}' -> {expected}, "
                                                   f"recorded {c.get('operator')}"))
    return out


# -------------------------------------------------------------------- slots
_PASSIVE_BY = re.compile(
    r"\b(?:shall|must|may)\s+(?:not\s+)?(?:\w+ly\s+)?be\s+(?:\w+ly\s+)?(\w+)\s+by\s+([^,.;:]{2,80})", re.I)


def slot_issues(rule: dict, sentence: str, party_names: set[str] | None = None) -> list[dict]:
    """Party and asset of a rule. `party_names`: merge keys of the entities typed Party."""
    out = []
    party, asset = rule.get("party"), rule.get("asset")
    if party and asset and group_key("class", str(party)) == group_key("class", str(asset)):
        out.append(_issue("party_is_asset", str(party)))
    elif asset and party_names and group_key("class", str(asset)) in party_names:
        out.append(_issue("asset_is_party", str(asset)))
    verb = _verb_pattern(rule)
    for m in _PASSIVE_BY.finditer(sentence) if party else ():
        passive_of_action = len(modal_cues(sentence)) == 1 or (verb and verb.match(m.group(1)))
        if passive_of_action and not name_in_quote(party, m.group(2)):
            out.append(_issue("passive_agent", f"'{m.group(0)[:80]}', party is {party}"))
            break
    return out


# ---------------------------------------------------------------- elements
def _rule_issues_on(kind: str, rule: dict, quote: Any, text: str | None,
                    party_names: set[str] | None) -> list[dict]:
    out = []
    q_issue = quote_issue(quote, text)
    if q_issue:
        out.append(q_issue)
    if q_issue and q_issue["code"] in ("quote_missing", "quote_header"):
        sentence = ""          # nothing to compare the rule with
    else:
        sentence = sentence_of(quote, text)
    for slot in ("party", "asset"):
        if rule.get(slot) and not name_in_quote(rule[slot], quote):
            out.append(_issue("entity_not_in_quote", f"{slot} {rule[slot]}"))
    if sentence:
        m_issue = modal_issue(kind, rule, sentence)
        out += [m_issue] if m_issue else []
        out += operator_issues(kind, rule, sentence)
    return out + slot_issues(rule, sentence, party_names)


def rule_issues(kind: str, rule: dict, text_of: dict[str, str] | None = None,
                party_names: set[str] | None = None) -> list[dict]:
    """Issues of a rule, chunk-level (`source`) or merged (`provenance`). With several
    evidence items an issue counts only if every item has it: one good quote is enough."""
    items = evidence_of(rule) or [{}]
    per_item = [_rule_issues_on(kind, rule, e.get("quote"), (text_of or {}).get(e.get("chunk_id")), party_names)
                for e in items]
    common = set.intersection(*({i["code"] for i in issues} for issues in per_item))
    return [i for i in per_item[0] if i["code"] in common]


def class_issues(cls: dict, text_of: dict[str, str] | None = None) -> list[dict]:
    items = evidence_of(cls) or [{}]
    per_item = []
    for e in items:
        issues = [quote_issue(e.get("quote"), (text_of or {}).get(e.get("chunk_id")))]
        if not name_in_quote(cls.get("name"), e.get("quote")):
            issues.append(_issue("entity_not_in_quote", f"class {cls.get('name')}"))
        per_item.append([i for i in issues if i])
    common = set.intersection(*({i["code"] for i in issues} for issues in per_item))
    return [i for i in per_item[0] if i["code"] in common]


def party_keys(onto: dict) -> set[str]:
    """Merge keys of the classes and individuals typed Party."""
    return {group_key("class", str(e["name"])) for section in ("classes", "individuals")
            for e in onto.get(section) or []
            if isinstance(e, dict) and e.get("type") == "Party" and e.get("name")}
