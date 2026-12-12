"""T16 statements as RDF candidate nodes, for the pipeline-built graph (T17).

    uv run python -m eurlex_ontology_generation.nonfit.statements_rdf <statements.jsonl> \
        --out <statements.ttl> [--l1-dir DIR --report <json>] [--no-reasoner]

Reads the side table of the statement step (nonfit/statements.py) and writes one node per
statement with the approved eo: terms, in the shape of the L2 Cellar builder
(ontology_build/cellar.py): an ``eo:ValidityStatement`` (kind, act, date or the wording that
fixes it) or an ``eo:Amendment`` (amending act, amended act, location, fd_375 operation).
Every node carries ``eo:status "candidate"``, ``eo:source "cellar"``, the verbatim sentence
of the act it rests on (``eo:quote``), the article and the chunk. Nothing is accepted here:
statements stay candidates until a review promotes them.

Dates: ``eo:onDate`` is the date the quote writes, else the one date Cellar gives (a relative
date such as "the twentieth day following ... publication" comes out computed; the wording
stays in ``eo:dateExpression``). The amendment operation is the one the quote's own formula
names (the act text is ground truth); Cellar's code is kept in a comment.

With ``--l1-dir`` the nodes are validated together with the gold graph (l0_schema.ttl,
l1_gold.ttl): SHACL with both shape sets and HermiT, as the T17 L2 report does.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

from ..ontology_build.cellar import CDM
from ..ontology_build.schema import CELEX, FD375, bind_prefixes, validate
from ..utils.rdf_export import DEFAULT_BASE_IRI, namespaces
from .scan import read_statements

STATUS = "candidate"
VALIDITY_KIND = {
    "entry_into_force": "entryIntoForce",
    "application": "application",
    "end_of_validity": "endOfValidity",
}
# catalog kind (the quote's own formula) -> fd_375 operation
OPERATION = {
    "replacement": "R",
    "addition": "J",
    "repeal": "A",
    "deletion": "DEL",
    "amendment": "M",
}
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
CELEX_ID = re.compile(r"3\d{4}[A-Z]{1,2}\d{4}")


def _one_date(*values: str) -> str:
    """The first value that is exactly one ISO date ('' when none is)."""
    return next((v for v in values if v and ISO_DATE.fullmatch(v)), "")


def node_id(s: dict) -> str:
    """Stable per statement: the same statement gets the same IRI in every run."""
    key = "|".join(
        str(s.get(k, "")) for k in ("CELEX", "construct", "kind", "applies_to", "quote")
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


class StatementGraph:
    """Candidate nodes for the statements of one or more runs (one graph)."""

    def __init__(self, base_iri: str = DEFAULT_BASE_IRI):
        ns = namespaces(base_iri)
        self.eo, self.pol = ns["eo"], ns["pol"]
        self.graph = bind_prefixes(Graph(), base_iri)
        self.graph.bind("cdm", CDM)
        self.skipped: list[dict] = []

    def add(self, s: dict) -> URIRef | None:
        """One node for statement ``s``; None (and the statement in ``skipped``) when the
        approved terms cannot hold it."""
        celex = s.get("CELEX", "")
        if not CELEX_ID.fullmatch(celex) or not s.get("quote"):
            return self._skip(s, "no act or no quote")
        if s.get("construct") == "validity":
            return self._validity(s, celex)
        if s.get("construct") == "amendment":
            return self._amendment(s, celex)
        return self._skip(s, f"construct {s.get('construct')!r} has no RDF form here")

    def _skip(self, s: dict, why: str) -> None:
        self.skipped.append({**s, "why": why})

    def _validity(self, s: dict, celex: str) -> URIRef | None:
        g, eo = self.graph, self.eo
        kind = VALIDITY_KIND.get(s.get("kind", ""))
        date = _one_date(s.get("date", ""), s.get("cellar_date", ""))
        if not kind:
            return self._skip(s, f"validity kind {s.get('kind')!r} is not approved")
        if not date and not s.get("date_expression"):
            return self._skip(s, "neither a date nor the wording that fixes it")
        node = self.pol[f"fact/statement/{celex}/{kind}-{node_id(s)}"]
        g.add((node, RDF.type, eo.ValidityStatement))
        g.add((node, eo.validityKind, eo[kind]))
        g.add((node, eo.validityOf, CELEX[celex]))
        if date:
            g.add((node, eo.onDate, Literal(date, datatype=XSD.date)))
            if not s.get("date"):
                g.add((node, RDFS.comment, Literal("Date computed by Cellar.")))
        if s.get("date_expression"):
            g.add((node, eo.dateExpression, Literal(s["date_expression"])))
        self._prov(node, s, celex)
        return node

    def _amendment(self, s: dict, celex: str) -> URIRef | None:
        g, eo = self.graph, self.eo
        target, op = s.get("applies_to", ""), OPERATION.get(s.get("kind", ""))
        if not CELEX_ID.fullmatch(target) or target == celex:
            return self._skip(s, f"amended act {target!r} is not another act's CELEX")
        if not op:
            return self._skip(s, f"amendment kind {s.get('kind')!r} is not approved")
        node = self.pol[f"fact/statement/{celex}/amendment-{node_id(s)}"]
        g.add((node, RDF.type, eo.Amendment))
        g.add((node, eo.amendingAct, CELEX[celex]))
        g.add((node, eo.amendedAct, CELEX[target]))
        g.add((CELEX[target], RDF.type, OWL.NamedIndividual))
        g.add((node, eo.amendmentOperation, FD375[op]))
        for loc in (s.get("location") or "").split("; "):
            if loc:
                g.add((node, eo.amendedLocation, Literal(loc)))
        date = _one_date(s.get("date", ""), s.get("cellar_date", ""))
        if date:
            g.add((node, eo.onDate, Literal(date, datatype=XSD.date)))
        if s.get("cellar_operation"):
            note = f"Cellar operation: {s['cellar_operation']}"
            g.add((node, RDFS.comment, Literal(note)))
        self._prov(node, s, celex)
        return node

    def _prov(self, node: URIRef, s: dict, celex: str) -> None:
        g, eo = self.graph, self.eo
        g.add((CELEX[celex], RDF.type, OWL.NamedIndividual))
        g.add((node, eo.status, Literal(STATUS)))
        g.add((node, eo.source, Literal(s.get("source") or "cellar")))
        g.add((node, eo.quote, Literal(s["quote"])))
        if s.get("article"):
            g.add((node, eo.article, Literal(s["article"])))
        if s.get("chunk_id"):
            g.add((node, RDFS.comment, Literal(f"chunk {s['chunk_id']}")))
        prop = s.get("cellar_property", "")
        if prop.startswith("cdm:"):
            g.add((node, RDFS.seeAlso, CDM[prop.split(":", 1)[1]]))


def statements_graph(
    stmts: list[dict], base_iri: str = DEFAULT_BASE_IRI
) -> tuple[Graph, list[dict]]:
    """The candidate graph of ``stmts`` and the statements it could not hold."""
    sg = StatementGraph(base_iri)
    for s in stmts:
        sg.add(s)
    return sg.graph, sg.skipped


def write_rdf(statements_path: str | Path, out: str | Path) -> dict:
    """Turtle file of a side table's statements; returns counts."""
    g, skipped = statements_graph(read_statements(statements_path))
    g.serialize(Path(out), format="turtle")
    eo = namespaces()["eo"]
    return {
        "validity": len(set(g.subjects(RDF.type, eo.ValidityStatement))),
        "amendment": len(set(g.subjects(RDF.type, eo.Amendment))),
        "skipped": len(skipped),
    }


def validate_with_gold(g: Graph, l1_dir: str | Path, reasoner: bool = True) -> dict:
    """SHACL (project + extension shapes) and HermiT on gold L0 + L1 alone and with ``g``."""
    l1_dir = Path(l1_dir)
    l0 = Graph().parse(l1_dir / "l0_schema.ttl")
    l1 = Graph().parse(l1_dir / "l1_gold.ttl")
    report = {}
    for name, parts in (("l0_l1", [l0, l1]), ("l0_l1_statements", [l0, l1, g])):
        full = Graph()
        for p in parts:
            full += p
        v = validate(full, reasoner=reasoner)
        report[name] = {
            "triples": len(full),
            "violations": v["violations"],
            "hermit": (v.get("hermit") or {}).get("consistent"),
        }
    return report


def _say(text: str) -> None:
    print(text)  # noqa: T201


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nonfit.statements_rdf")
    ap.add_argument("statements", help="statements.jsonl of the statement step")
    ap.add_argument("--out", required=True, help="Turtle file to write")
    ap.add_argument("--l1-dir", default="", help="gold build folder (L0 + L1)")
    ap.add_argument("--report", default="", help="JSON file for the validation report")
    ap.add_argument("--no-reasoner", action="store_true")
    a = ap.parse_args(argv)
    summary = write_rdf(a.statements, a.out)
    if a.l1_dir:
        g = Graph().parse(a.out)
        summary["validation"] = validate_with_gold(g, a.l1_dir, not a.no_reasoner)
    if a.report:
        Path(a.report).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    _say(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
