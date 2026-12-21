"""T17 item 4: per-act candidate graphs built from a finished pipeline run (no model call).

    uv run python -m eurlex_ontology_generation.ontology_build.pipeline_graph --run <run folder> \
        --out <build folder> --sources <gold source folder> [<more>] [--statements <statements.ttl>] \
        [--verdicts <chunk_judged.csv>] [--accepted <accepted layer folder>] [--final latest|scorer]

What goes in (all as candidates: ``eo:status "candidate"``):
- every rule of the run's final per-chunk ontologies whose ``evidence`` quote is found verbatim in the
  act's source text: an ODRL Permission / Prohibition / Duty under one ``odrl:Set`` per act, with its
  action, assignee and target (entities in their own ``entity/pipeline/`` namespace, so they never
  touch an accepted gold entity), constraints, ``eo:source "pipeline"`` and the quote;
- the statement step's Cellar facts (``statements.ttl``) of the act, when their quote is verbatim.

What stays out, and is counted in ``build_manifest.json``: rules without a quote or with a quote the act
text does not hold, statements likewise, and entity-to-entity links (``relationships``, ``is_a`` to a
non-upper class), because the pipeline gives them no quote. Typing of an entity under the upper ontology
is scaffolding, not a link, and is written.

The manifest also records the accepted layer files (L0-L3) and their sha256 at build time and the judge
verdicts of the run, so that ``graph_check`` can test the build on its own.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS

from ..nonfit.record import norm
from ..postpass.common import Chunk, iter_rules, load_run
from ..utils.constraint_groups import constraint_slots
from ..utils.rdf_export import (
    DEFAULT_BASE_IRI,
    EU_CURRENCY,
    ODRL,
    RULE_CLASS,
    RULE_LINK,
    _typed_right_operand,
    local_name,
    namespaces,
    parse_celex,
)
from ..utils.vocabulary import Vocabulary, load_vocabulary
from .schema import CELEX, bind_prefixes

SOURCE = "pipeline"
STATUS = "candidate"
KIND = {
    "permissions": "permissions",
    "prohibitions": "prohibitions",
    "duties": "duties",
    "obligations": "duties",
}
ACCEPTED_FILES = ("l0_schema.ttl", "l1_gold.ttl", "l2_cellar.ttl", "l3_identity.ttl")
DEFAULT_ACCEPTED = Path("E:/EurLex/runs/2026-12-03_t17-l3-identity/build")
MANIFEST = "build_manifest.json"
RULE_ID_PREFIX = "pipeline rule "
DEFAULT_UPPER = {"Party": "PartyRole", "Asset": "Resource"}
# the label pattern of the project shape "ODRL meta-model term used as an entity name" (resources/shapes.ttl)
META_MODEL = re.compile(
    r"(?i)(permission|prohibition|obligation|constraint|assignee|assigner|rights ?holder|refinement|duty ?target)"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def accepted_files(folder: Path) -> dict[str, str]:
    """sha256 of each accepted layer file present in ``folder`` (L0 schema is required)."""
    folder = Path(folder)
    if not (folder / ACCEPTED_FILES[0]).is_file():
        raise FileNotFoundError(f"no {ACCEPTED_FILES[0]} in {folder}")
    return {
        name: sha256(folder / name)
        for name in ACCEPTED_FILES
        if (folder / name).is_file()
    }


def find_source(celex: str, sources: list[Path]) -> Path | None:
    for d in sources:
        p = Path(d) / f"{celex}.txt"
        if p.is_file():
            return p
    return None


def quote_problem(quote: str, act_text_norm: str) -> str | None:
    """None when ``quote`` is found verbatim (normalised as the scorer does) in the act text."""
    if not (quote or "").strip():
        return "no quote"
    if norm(quote) not in act_text_norm:
        return "quote not found in the act text"
    return None


APOSTROPHES = "'‘’`´ʼ"


def recover_quote(quote: str, act_text: str) -> str | None:
    """The act's own wording of ``quote`` when the two differ only by apostrophes, else None.

    The model sometimes drops an apostrophe when it copies a sentence ("the Institutes staff" for "the Institute’s
    staff"); after normalisation that is "institutes" against "institute s", so the quote is not found although
    every word is the act's. The span returned is cut from the act text itself, so it is verbatim and passes the
    graph check's quote test unchanged. Words must match in order, with only spacing and punctuation between them.
    """
    tokens = norm(re.sub(f"[{APOSTROPHES}]", "", quote or "")).split()
    if not tokens:
        return None
    apostrophe = f"[{APOSTROPHES}]?"
    words = [apostrophe.join(re.escape(ch) for ch in t) for t in tokens]
    rx = re.compile(
        r"(?<![A-Za-z0-9])" + r"[^A-Za-z0-9%]+".join(words) + r"(?![A-Za-z0-9])",
        re.IGNORECASE,
    )
    m = rx.search(act_text)
    return m.group(0) if m else None


class PipelineGraphBuilder:
    """Candidate graphs, one per act, from the final ontologies of one run."""

    def __init__(
        self, base_iri: str = DEFAULT_BASE_IRI, vocab: Vocabulary | None = None
    ):
        self.base_iri = base_iri
        self.vocab = vocab or load_vocabulary()
        ns = namespaces(base_iri)
        self.eo, self.act, self.pol = ns["eo"], ns["act"], ns["pol"]
        self.pent = Namespace(str(ns["ent"]) + "pipeline/")
        self.graphs: dict[str, Graph] = {}
        self.entities: dict[str, dict] = {}  # name -> first class spec seen
        self.entity_conflicts: list[str] = []
        self.kept: list[dict] = []
        self.dropped: list[dict] = []
        self.counts: dict[str, Counter] = {}

    # ----------------------------------------------------------------- helpers
    def graph(self, celex: str) -> Graph:
        if celex not in self.graphs:
            self.graphs[celex] = bind_prefixes(Graph(), self.base_iri)
            self.counts[celex] = Counter()
        return self.graphs[celex]

    def ent_iri(self, name: str) -> URIRef:
        return self.pent[local_name(name)]

    def upper_of(self, spec: dict) -> str:
        """The upper class: ``is_a`` when it is one; else the default of the model's own core type."""
        is_a = spec.get("is_a")
        if is_a in self.vocab.upper:
            return is_a
        return DEFAULT_UPPER.get(str(spec.get("type") or ""), "Concept")

    def core_of(self, name: str) -> str | None:
        spec = self.entities.get(name)
        return self.vocab.core_type_of(self.upper_of(spec)) if spec else None

    def meta_model_name(self, name: str) -> bool:
        """True when the project shapes would refuse ``name`` as an entity label (an ODRL meta-model term)."""
        return bool(META_MODEL.search(name) or self.vocab.metamodel_leakage(name))

    def role_entity(self, name: str, role: str) -> str | None:
        """Core type of the entity a rule names as assignee (role Party) or target (role Asset). An entity the
        run never defined gets the role's default class, as the ODRL ranges imply; a defined one keeps its type."""
        if name not in self.entities:
            self.entities[name] = {
                "kind": "class",
                "is_a": DEFAULT_UPPER[role],
                "label": name,
                "_celex": "",
                "_from_role": role,
            }
        return self.core_of(name)

    def _remember_classes(self, celex: str, onto: dict) -> None:
        for c in onto.get("classes") or []:
            if not isinstance(c, dict) or not c.get("name"):
                continue
            name = str(c["name"])
            spec = {
                "kind": c.get("kind"),
                "is_a": c.get("is_a"),
                "label": name,
                "_celex": celex,
            }
            old = self.entities.get(name)
            if old is None:
                self.entities[name] = spec
            elif (old.get("kind"), self.upper_of(old)) != (
                spec.get("kind"),
                self.upper_of(spec),
            ):
                self.entity_conflicts.append(
                    f"{name}: {old.get('kind')}/{self.upper_of(old)} ({old['_celex']}) vs "
                    f"{spec.get('kind')}/{self.upper_of(spec)} ({celex})"
                )
            if c.get("is_a") and c.get("is_a") not in self.vocab.upper:
                self.counts.setdefault(celex, Counter())[
                    "links_not_written_no_quote"
                ] += 1
        for r in onto.get("relationships") or []:
            if isinstance(r, dict):
                self.counts.setdefault(celex, Counter())[
                    "links_not_written_no_quote"
                ] += 1

    def _type_entity(self, g: Graph, name: str) -> URIRef:
        node = self.ent_iri(name)
        if (node, self.eo.source, Literal(SOURCE)) in g:
            return node
        spec = self.entities.get(name) or {"kind": "class", "is_a": None}
        upper = self.upper_of(spec)
        if spec.get("kind") == "individual":
            g.add((node, RDF.type, OWL.NamedIndividual))
            g.add((node, RDF.type, self.eo[upper]))
        else:
            g.add((node, RDF.type, OWL.Class))
            g.add((node, RDFS.subClassOf, self.eo[upper]))
        g.add((node, RDFS.label, Literal(name, lang="en")))
        g.add(
            (
                node,
                self.eo.entityKind,
                Literal("individual" if spec.get("kind") == "individual" else "class"),
            )
        )
        core = self.vocab.core_type_of(upper)
        if core:
            g.add((node, self.eo.coreType, Literal(core)))
        g.add((node, self.eo.status, Literal(STATUS)))
        g.add((node, self.eo.source, Literal(SOURCE)))
        return node

    def _policy(self, g: Graph, celex: str) -> URIRef:
        policy = self.pol[f"pipeline/act/{celex}"]
        if (policy, RDF.type, ODRL.Set) in g:
            return policy
        info = parse_celex(celex)
        g.add((policy, RDF.type, ODRL.Set))
        g.add((policy, ODRL.uid, policy))
        g.add((policy, ODRL.profile, URIRef(str(self.eo).rstrip("#"))))
        g.add(
            (
                policy,
                RDFS.label,
                Literal(
                    f"Pipeline rules of {info['label']} (CELEX {celex})", lang="en"
                ),
            )
        )
        g.add((policy, self.eo.celex, Literal(celex)))
        g.add((policy, self.eo.actType, Literal(info["act_type"])))
        g.add((policy, RDFS.seeAlso, CELEX[celex]))
        g.add((policy, self.eo.source, Literal(SOURCE)))
        g.add((policy, self.eo.status, Literal(STATUS)))
        g.add((CELEX[celex], RDF.type, OWL.NamedIndividual))
        return policy

    def _constraints(self, g: Graph, node: URIRef, constraints: list) -> None:
        """A rule's constraints; alternatives (same ``group``, BACKLOG item 8) become one
        odrl:LogicalConstraint with one odrl:or per member (ODRL 2.2 §2.5.2)."""
        for c, holder, link in constraint_slots(g, node, constraints):
            self._constraint(g, holder, c, link=link)

    def _constraint(self, g: Graph, node, c: dict, link=ODRL.constraint) -> None:
        left = (
            c.get("left_operand")
            if c.get("left_operand") in self.vocab.left_operands
            else "condition"
        )
        op = c.get("operator") if c.get("operator") in self.vocab.operators else "eq"
        spec = self.vocab.left_operands.get(left) or {}
        cn = BNode()
        g.add((cn, RDF.type, ODRL.Constraint))
        g.add((cn, ODRL.leftOperand, ODRL[left] if spec.get("odrl") else self.eo[left]))
        g.add((cn, ODRL.operator, ODRL[op]))
        g.add(
            (cn, ODRL.rightOperand, _typed_right_operand(left, c.get("right_operand")))
        )
        unit = str(c.get("unit") or "").strip()
        if re.fullmatch(r"[A-Z]{3}", unit):
            g.add((cn, ODRL.unit, EU_CURRENCY[unit]))
        g.add((node, link, cn))

    # -------------------------------------------------------------- one chunk
    def drop_reason(self, r: dict, act_text_norm: str) -> str | None:
        """Why rule ``r`` cannot go into the graph (None when it can)."""
        party = str(r.get("party") or "").strip()
        why = quote_problem(str(r.get("evidence") or ""), act_text_norm)
        if why:
            return why
        if not party:
            return "no assignee"
        if self.meta_model_name(party):
            return "assignee name is an ODRL meta-model term"
        return None

    def _action(self, g: Graph, node: URIRef, action: str) -> None:
        if action in self.vocab.actions:
            g.add((node, ODRL.action, self.act[action]))
            return
        a = self.act[local_name(action or "unknown_action")]
        g.add((a, RDF.type, ODRL.Action))
        g.add(
            (
                a,
                RDFS.comment,
                Literal("Action outside the controlled vocabulary.", lang="en"),
            )
        )
        g.add((node, ODRL.action, a))

    def _assignee(self, g: Graph, node: URIRef, party: str, cnt: Counter) -> None:
        """odrl:assignee for a party; a subject typed as a thing (the act names no bearer, e.g. a passive
        "each consignment shall be accompanied by ...") is kept only as eo:assigneeText (Jernej 2026-12-21)."""
        if self.role_entity(party, "Party") == "Party":
            g.add((node, ODRL.assignee, self._type_entity(g, party)))
        else:
            cnt["assignee_not_written_non_party"] += 1

    def _target(self, g: Graph, node: URIRef, asset: str, cnt: Counter) -> None:
        if not asset:
            return
        if self.meta_model_name(asset):
            cnt["target_not_written_meta_model_name"] += 1
        elif self.role_entity(asset, "Asset") == "Asset":
            g.add((node, ODRL.target, self._type_entity(g, asset)))
        else:
            cnt["target_not_written_not_an_asset"] += 1

    def write_rule(
        self, celex: str, node: URIRef, kind: str, r: dict, rid: str
    ) -> None:
        g, cnt = self.graph(celex), self.counts[celex]
        party = str(r.get("party") or "").strip()
        g.add((self._policy(g, celex), RULE_LINK[kind], node))
        g.add((node, RDF.type, RULE_CLASS[kind]))
        self._action(g, node, str(r.get("action") or "").strip())
        self._assignee(g, node, party, cnt)
        self._target(g, node, str(r.get("asset") or "").strip(), cnt)
        self._constraints(g, node, r.get("constraints") or [])
        texts = (
            (self.eo.actionLabel, r.get("action_label")),
            (self.eo.actionObject, r.get("action_object")),
            (self.eo.assigneeText, party),
        )
        for prop, value in texts:
            if value:
                g.add((node, prop, Literal(str(value))))
        g.add((node, self.eo.quote, Literal(str(r["evidence"]).strip())))
        # the run's rule id goes in a comment: no new eo: term for it
        g.add((node, RDFS.comment, Literal(f"{RULE_ID_PREFIX}{rid}")))
        g.add((node, self.eo.source, Literal(SOURCE)))
        g.add((node, self.eo.status, Literal(STATUS)))

    @staticmethod
    def _with_act_quote(
        r: dict, act_text_norm: str, act_text: str, cnt: Counter
    ) -> dict:
        """``r``, or a copy whose quote is the act's own wording when the model's differs only by apostrophes."""
        evidence = str(r.get("evidence") or "")
        if not act_text or not quote_problem(evidence, act_text_norm):
            return r
        recovered = recover_quote(evidence, act_text)
        if not recovered:
            return r
        cnt["quotes_recovered_apostrophes"] += 1
        return {**r, "evidence": recovered}

    def add_chunk(self, chunk: Chunk, act_text_norm: str, act_text: str = "") -> None:
        """Write the chunk's rules; with ``act_text``, a quote that differs from the act only by apostrophes
        is replaced by the act's own wording (``recover_quote``) and counted, instead of dropping the rule."""
        celex, onto = chunk.celex, chunk.ontology
        self.graph(celex)
        cnt = self.counts[celex]
        if onto is None:
            cnt["chunks_invalid"] += 1
            return
        self._remember_classes(celex, onto)
        for n, kind, _i, model_rule in iter_rules(onto):
            rid, k = f"{chunk.chunk_id}#{n}", KIND[kind]
            cnt[f"{k}_total"] += 1
            r = self._with_act_quote(model_rule, act_text_norm, act_text, cnt)
            why = self.drop_reason(r, act_text_norm)
            if why:
                cnt[f"{k}_dropped"] += 1
                cnt[f"rules_dropped:{why}"] += 1
                self.dropped.append(
                    {"celex": celex, "rid": rid, "node_type": k, "why": why}
                )
                continue
            node = self.pol[f"pipeline/rule/{chunk.chunk_id}-{n}"]
            self.write_rule(celex, node, k, r, rid)
            cnt[f"{k}_kept"] += 1
            self.kept.append(
                {"celex": celex, "rid": rid, "node_type": k, "node": str(node)}
            )

    # ------------------------------------------------------------ exceptions
    def add_exceptions(self, links: list[dict]) -> None:
        """``eo:overrides`` between two kept rules of one act (exception -> general rule, T5 model), from the
        exception post-pass (postpass/relations.py; columns source, target = rule ids). The policy then
        declares ``odrl:conflict eo:priority``, as the gold layer does. A link with an end not in the graph
        is counted, not written."""
        node_of = {(k["celex"], k["rid"]): URIRef(k["node"]) for k in self.kept}
        for lk in links:
            src, tgt = str(lk.get("source") or ""), str(lk.get("target") or "")
            celex = src.split("_", 1)[0]
            a, b = node_of.get((celex, src)), node_of.get((celex, tgt))
            if a is None or b is None or a == b:
                self.counts[celex]["exceptions_not_written_end_not_in_graph"] += 1
                continue
            g = self.graph(celex)
            g.add((a, self.eo.overrides, b))
            g.add((self._policy(g, celex), ODRL.conflict, self.eo.priority))
            self.counts[celex]["exceptions_written"] += 1

    # ------------------------------------------------------------ statements
    def add_statements(self, statements: Graph, texts_norm: dict[str, str]) -> None:
        """Copy each Cellar statement node of a built act, when its quote is verbatim in the act text."""
        eo = self.eo
        for kind, typ, act_prop in (
            ("validity", eo.ValidityStatement, eo.validityOf),
            ("amendment", eo.Amendment, eo.amendingAct),
        ):
            for node in sorted(set(statements.subjects(RDF.type, typ))):
                act = statements.value(node, act_prop)
                celex = str(act).rsplit("/", 1)[-1] if act is not None else ""
                if celex not in texts_norm:
                    continue
                g = self.graph(celex)
                self.counts[celex][f"{kind}_total"] += 1
                why = quote_problem(
                    str(statements.value(node, eo.quote) or ""), texts_norm[celex]
                )
                if why:
                    self.counts[celex][f"{kind}_dropped"] += 1
                    self.dropped.append(
                        {
                            "celex": celex,
                            "rid": str(node),
                            "node_type": kind,
                            "why": why,
                        }
                    )
                    continue
                for p, o in statements.predicate_objects(node):
                    g.add((node, p, o))
                for o in (act, statements.value(node, eo.amendedAct)):
                    if o is not None:
                        g.add((o, RDF.type, OWL.NamedIndividual))
                self.counts[celex][f"{kind}_kept"] += 1
                self.kept.append(
                    {
                        "celex": celex,
                        "rid": str(node),
                        "node_type": kind,
                        "node": str(node),
                    }
                )


def build(  # noqa: PLR0913
    run: Path,
    out: Path,
    sources: list[Path],
    statements: Path | None = None,
    verdicts: Path | None = None,
    accepted: Path = DEFAULT_ACCEPTED,
    final: str = "latest",
    acts: list[str] | None = None,
    base_iri: str = DEFAULT_BASE_IRI,
    exceptions: Path | None = None,
) -> dict:
    """Write ``<out>/<CELEX>.ttl`` per act and ``<out>/build_manifest.json``; return the manifest."""
    chunks = [c for c in load_run(run, final) if not acts or c.celex in acts]
    return write_build(
        chunks,
        out,
        sources,
        statements,
        verdicts,
        accepted,
        {"run": str(run), "final": final},
        base_iri,
        exceptions,
    )


def read_links(path: Path) -> list[dict]:
    """Rows of the exception post-pass's links CSV (source, target, relation, how, reason)."""
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_build(  # noqa: PLR0913
    chunks: list[Chunk],
    out: Path,
    sources: list[Path],
    statements: Path | None = None,
    verdicts: Path | None = None,
    accepted: Path = DEFAULT_ACCEPTED,
    about: dict | None = None,
    base_iri: str = DEFAULT_BASE_IRI,
    exceptions: Path | None = None,
) -> dict:
    """The build of ``chunks`` (final ontologies of one run); see ``build``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    accepted_sha = accepted_files(accepted)
    texts: dict[str, str] = {}
    texts_norm: dict[str, str] = {}
    missing: list[str] = []
    for celex in sorted({c.celex for c in chunks}):
        src = find_source(celex, sources)
        if src is None:
            missing.append(celex)
        else:
            texts[celex] = src.read_text(encoding="utf-8")
            texts_norm[celex] = norm(texts[celex])
    if missing:
        raise FileNotFoundError(
            f"no source text for {missing} in {[str(s) for s in sources]}"
        )
    b = PipelineGraphBuilder(base_iri)
    for c in chunks:
        b.add_chunk(c, texts_norm[c.celex], texts[c.celex])
    if exceptions:
        b.add_exceptions(read_links(exceptions))
    if statements:
        b.add_statements(Graph().parse(statements), texts_norm)
    files = {}
    for celex, g in sorted(b.graphs.items()):
        path = out / f"{celex}.ttl"
        g.serialize(path, format="turtle")
        files[celex] = path.name
    manifest = {
        "run": "",
        "final": "",
        **(about or {}),
        "statements": str(statements or ""),
        "exceptions": str(exceptions or ""),
        "verdicts": str(verdicts or ""),
        "sources": [str(s) for s in sources],
        "accepted_dir": str(accepted),
        "accepted_sha256": accepted_sha,
        "base_iri": base_iri,
        "acts": files,
        "counts": {
            celex: dict(sorted(c.items())) for celex, c in sorted(b.counts.items())
        },
        "entity_conflicts": b.entity_conflicts,
        "kept": b.kept,
        "dropped": b.dropped,
    }
    (out / MANIFEST).write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="ontology_build.pipeline_graph", description=__doc__.split("\n")[0]
    )
    ap.add_argument(
        "--run", required=True, help="finished run folder (data/04_feature/...)"
    )
    ap.add_argument("--out", required=True, help="build folder to write")
    ap.add_argument(
        "--sources", required=True, nargs="+", help="folders with <CELEX>.txt act texts"
    )
    ap.add_argument(
        "--statements", default="", help="statements.ttl of the statement step"
    )
    ap.add_argument(
        "--verdicts", default="", help="the run's <name>_chunk_judged.csv (scorer v3)"
    )
    ap.add_argument(
        "--accepted",
        default=str(DEFAULT_ACCEPTED),
        help="folder with the accepted layers L0-L3",
    )
    ap.add_argument("--final", default="latest", choices=("latest", "scorer"))
    ap.add_argument("--acts", nargs="*", default=None, help="only these CELEX ids")
    ap.add_argument(
        "--exceptions",
        default="",
        help="exception links CSV of the post-pass (<run>/postpass/exception_links.csv)",
    )
    a = ap.parse_args(argv)
    m = build(
        Path(a.run),
        Path(a.out),
        [Path(s) for s in a.sources],
        Path(a.statements) if a.statements else None,
        Path(a.verdicts) if a.verdicts else None,
        Path(a.accepted),
        a.final,
        a.acts,
        exceptions=Path(a.exceptions) if a.exceptions else None,
    )
    total = Counter()
    for c in m["counts"].values():
        total.update(c)
    summary = {
        "acts": len(m["acts"]),
        "counts": dict(sorted(total.items())),
        "entity_conflicts": len(m["entity_conflicts"]),
    }
    print(json.dumps(summary, indent=1))  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
