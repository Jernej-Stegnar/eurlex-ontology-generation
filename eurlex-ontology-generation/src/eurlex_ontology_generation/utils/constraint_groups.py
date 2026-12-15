"""Alternative conditions on one rule (BACKLOG item 8, construct ``constraint_groups``, off by default).

ODRL 2.2 (Information Model §2.5.3, §2.6): all constraints on a rule must be satisfied; a Logical
Constraint (§2.5.2) combines two or more existing Constraints with one operand (``or``, ``xone``,
``and``, ``andSequence``), and its operand values must be Constraint instances (Vocabulary §3.17), so a
logical constraint does not contain another one. A rule's conditions are therefore an AND of single
constraints and ``odrl:or`` groups of single constraints, one level deep.

In the extraction JSON a constraint carries ``group`` (int): 0 or absent = a condition on its own;
constraints that share a number >= 1 are alternatives. These helpers clean that field after
normalisation and split a rule's constraints for the RDF writers.
"""

from __future__ import annotations

from collections.abc import Iterator

from rdflib import BNode, Graph, Namespace
from rdflib.namespace import RDF

ODRL = Namespace("http://www.w3.org/ns/odrl/2/")
# a logical constraint compares two or more constraints (ODRL 2.2 §2.5.2)
MIN_MEMBERS = 2


def _group(c: dict) -> int:
    g = c.get("group")
    return g if isinstance(g, int) and not isinstance(g, bool) and g > 0 else 0


def clean_groups(constraints: list[dict]) -> list[dict]:
    """Keep ``group`` only where two or more constraints share a number; renumber 1, 2, ... in order of
    first appearance. Constraints without a valid group lose the key, so output without groups is unchanged."""
    counts: dict[int, int] = {}
    for c in constraints:
        if _group(c):
            counts[_group(c)] = counts.get(_group(c), 0) + 1
    renumber: dict[int, int] = {}
    out = []
    for c in constraints:
        g = _group(c)
        kept = {k: v for k, v in c.items() if k != "group"}
        if g and counts[g] >= MIN_MEMBERS:
            renumber.setdefault(g, len(renumber) + 1)
            kept["group"] = renumber[g]
        out.append(kept)
    return out


def split_groups(constraints: list[dict]) -> list[dict | list[dict]]:
    """A rule's constraints as RDF writers need them: a dict for a single constraint, a list of dicts for
    an alternative group (two or more members), in order of first appearance."""
    cleaned = clean_groups([c for c in constraints if isinstance(c, dict)])
    out: list[dict | list[dict]] = []
    where: dict[int, list[dict]] = {}
    for c in cleaned:
        g = c.get("group", 0)
        if not g:
            out.append(c)
        elif g in where:
            where[g].append(c)
        else:
            where[g] = [c]
            out.append(where[g])
    return out


def constraint_slots(
    g: Graph, rule, constraints: list[dict]
) -> Iterator[tuple[dict, object, object]]:
    """Yield (constraint, holder, link) for an RDF writer: a single constraint hangs on the rule
    (``odrl:constraint``); the members of an alternative group hang on one new odrl:LogicalConstraint
    (``odrl:or``), which this adds to ``g`` under the rule. Members without a left operand are skipped
    by the writer, so a group is written only when two or more members have one."""
    for item in split_groups(constraints):
        members = item if isinstance(item, list) else [item]
        if len([c for c in members if c.get("left_operand")]) < MIN_MEMBERS:
            yield from ((c, rule, ODRL.constraint) for c in members)
            continue
        lc = BNode()
        g.add((lc, RDF.type, ODRL.LogicalConstraint))
        g.add((rule, ODRL.constraint, lc))
        yield from ((c, lc, ODRL["or"]) for c in members)
