"""T17 item 4: pass/fail check of a pipeline-built graph, and its report.

    uv run python -m eurlex_ontology_generation.ontology_build.graph_check --build <build folder> \
        --sources <gold source folder> [<more>] [--no-reasoner] [--floors <floors.json>]

Exit 0 only when all of these hold (exit 1 otherwise, 2 when the check cannot run):
1. the accepted layers (L0-L3 files named in the build manifest) are byte-identical to what the build read;
2. the pipeline graph says nothing new about an accepted subject (every triple it has about a node of the
   accepted graph is already in the accepted graph);
3. every rule, fact and link node of the pipeline graph carries an ``eo:quote`` found verbatim in its act's
   source text;
4. SHACL (project + extension shapes) on accepted + pipeline has no violation that accepted alone lacks
   (the known list is the accepted layers' own violations);
5. HermiT finds accepted + pipeline consistent;
6. only with ``--floors``: the totals reach the floors in the JSON file, any of
   ``{"min_rule_rows_with_graph_node_pct": 70, "max_rules_dropped_quote_pct": 10}`` (percent). The values
   are Jernej's to set; without the flag no floor is checked.

Writes ``<build>/graph_report.json``: the result of each check, and per act and node type the nodes kept,
the pipeline nodes dropped for a missing or unfound quote, and the gold rows with a matching pipeline node
(from the judge verdicts named in the manifest).

Limit: a verbatim quote proves that a node is grounded in the act, not that it is right; rightness rests on
the scorer's agreement numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from pyshacl import validate
from rdflib import BNode, Graph, URIRef
from rdflib.namespace import OWL, RDF, SH

from ..nonfit.record import norm
from ..utils.rdf_export import DEFAULT_BASE_IRI, ODRL, namespaces
from ..utils.rdf_validate import load_shapes, reasoner_check
from .pipeline_graph import MANIFEST, find_source, sha256
from .schema import EXTENSION_SHAPES_PATH

REPORT = "graph_report.json"
RULE_TYPES = {
    ODRL.Permission: "permissions",
    ODRL.Prohibition: "prohibitions",
    ODRL.Duty: "duties",
}
RULE_LINKS = (ODRL.permission, ODRL.prohibition, ODRL.obligation)
QUOTE_REASONS = ("no quote", "quote not found in the act text")
# floor name -> (totals key, True when the floor is a minimum)
FLOORS = {
    "min_rule_rows_with_graph_node_pct": ("agreement_rule_rows_graph", True),
    "max_rules_dropped_quote_pct": ("rules_dropped_quote_share", False),
}


class CheckError(Exception):
    """The check cannot run (exit 2)."""


# ------------------------------------------------------------------------------------------- inputs
def load_build(build: Path) -> tuple[dict, Graph]:
    mpath = Path(build) / MANIFEST
    if not mpath.is_file():
        raise CheckError(f"no {MANIFEST} in {build}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    g = Graph()
    for name in manifest["acts"].values():
        g.parse(Path(build) / name, format="turtle")
    return manifest, g


def load_accepted(manifest: dict) -> Graph:
    g = Graph()
    for name in manifest["accepted_sha256"]:
        g.parse(Path(manifest["accepted_dir"]) / name, format="turtle")
    return g


# ------------------------------------------------------------------------------------------- checks
def check_accepted_unchanged(manifest: dict) -> list[str]:
    out = []
    folder = Path(manifest["accepted_dir"])
    for name, want in manifest["accepted_sha256"].items():
        path = folder / name
        if not path.is_file():
            out.append(f"accepted layer {name} is missing")
        elif sha256(path) != want:
            out.append(f"accepted layer {name} changed since the build")
    return out


def check_no_new_accepted_triples(pipe: Graph, accepted: Graph) -> list[str]:
    acc_subjects = {s for s in accepted.subjects() if isinstance(s, URIRef)}
    out = []
    for s in sorted(
        {s for s in pipe.subjects() if isinstance(s, URIRef)} & acc_subjects
    ):
        for p, o in pipe.predicate_objects(s):
            if (s, p, o) not in accepted:
                out.append(f"new statement about accepted node {s}: {p} {o}")
    return out


def node_act(g: Graph, node, eo) -> str:
    """CELEX of the act a node belongs to ('' when unknown)."""
    for link in RULE_LINKS:
        for policy in g.subjects(link, node):
            celex = g.value(policy, eo.celex)
            if celex is not None:
                return str(celex)
    for prop in (eo.validityOf, eo.amendingAct):
        act = g.value(node, prop)
        if act is not None:
            return str(act).rsplit("/", 1)[-1]
    return ""


def grounded_nodes(g: Graph, eo) -> list[tuple[object, str]]:
    """(node, node type) for every rule, fact and link node of the graph."""
    out = [(n, k) for cls, k in RULE_TYPES.items() for n in g.subjects(RDF.type, cls)]
    out += [(n, "validity") for n in g.subjects(RDF.type, eo.ValidityStatement)]
    out += [(n, "amendment") for n in g.subjects(RDF.type, eo.Amendment)]
    out += [(n, "link") for n in g.subjects(RDF.type, OWL.Axiom)]
    return sorted(set(out), key=lambda x: str(x[0]))


def check_quotes(pipe: Graph, eo, sources: list[Path]) -> tuple[list[str], Counter]:
    texts: dict[str, str] = {}
    out, kept = [], Counter()
    for node, kind in grounded_nodes(pipe, eo):
        celex = node_act(pipe, node, eo)
        if kind == "link":
            src = pipe.value(node, OWL.annotatedSource)
            celex = celex or ""
            label = f"link on {src}"
        else:
            label = str(node)
        if not celex:
            out.append(f"{label}: no act found for the node")
            continue
        if celex not in texts:
            p = find_source(celex, sources)
            if p is None:
                raise CheckError(
                    f"no source text for {celex} in {[str(s) for s in sources]}"
                )
            texts[celex] = norm(p.read_text(encoding="utf-8"))
        quotes = [str(q) for q in pipe.objects(node, eo.quote)]
        if not quotes or not any(q.strip() for q in quotes):
            out.append(f"{label} ({celex}): no eo:quote")
        elif any(norm(q) not in texts[celex] for q in quotes):
            out.append(
                f"{label} ({celex}): eo:quote not found verbatim in the act text"
            )
        else:
            kept[(celex, kind)] += 1
    return out, kept


def violation_keys(data: Graph, base_iri: str) -> Counter:
    """Every SHACL violation of both shape sets, as (message, path, focus) with blank nodes anonymised."""
    keys: Counter = Counter()
    for shapes_path in (None, str(EXTENSION_SHAPES_PATH)):
        _, report, _ = validate(
            data_graph=data,
            shacl_graph=load_shapes(shapes_path, base_iri),
            inference="none",
            abort_on_first=False,
            allow_warnings=True,
            meta_shacl=False,
            advanced=True,
        )
        if not isinstance(report, Graph):
            raise CheckError(f"SHACL could not run: {report}")
        for r in report.subjects(SH.resultSeverity, SH.Violation):
            focus = report.value(r, SH.focusNode)
            msg = str(
                report.value(r, SH.resultMessage)
                or report.value(r, SH.sourceConstraintComponent)
            )
            path = str(report.value(r, SH.resultPath) or "")
            keys[
                (msg, path, "_:blank" if isinstance(focus, BNode) else str(focus))
            ] += 1
    return keys


def check_shacl(accepted: Graph, pipe: Graph, base_iri: str) -> tuple[list[str], dict]:
    known = violation_keys(accepted, base_iri)
    both = violation_keys(accepted + pipe, base_iri)
    new = both - known
    out = [
        f"SHACL violation outside the known list: {m} (path {p or '-'}, focus {f}) x{n}"
        for (m, p, f), n in sorted(new.items())
    ]
    return out, {
        "known": sum(known.values()),
        "with_pipeline": sum(both.values()),
        "new": sum(new.values()),
    }


def load_floors(path: Path) -> dict[str, float]:
    """Floors from a JSON file; an unknown name or a non-number cannot be checked (CheckError)."""
    floors = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(floors, dict) or not floors:
        raise CheckError(f"floors file {path} must be a non-empty JSON object")
    unknown = sorted(set(floors) - set(FLOORS))
    if unknown:
        raise CheckError(f"unknown floors {unknown}; known: {sorted(FLOORS)}")
    bad = sorted(k for k, v in floors.items() if not isinstance(v, (int, float)))
    if bad:
        raise CheckError(f"floors {bad} are not numbers")
    return floors


def check_floors(tot: dict, floors: dict[str, float]) -> list[str]:
    """One problem per floor the totals miss; a floor whose measure is absent cannot be checked."""
    out = []
    for name, want in sorted(floors.items()):
        key, is_min = FLOORS[name]
        share = tot.get(key)
        if share is None:
            raise CheckError(
                f"floor {name} needs totals[{key}], which this build lacks"
            )
        got = 100 * share
        if (got < want) if is_min else (got > want):
            sign = ">=" if is_min else "<="
            out.append(f"{name}: {got:.1f}% misses the floor {sign} {want:g}%")
    return out


# ------------------------------------------------------------------------------------------- report
def gold_counts(manifest: dict, sources: list[Path]) -> dict[str, dict]:
    """Per act: gold rows, gold rows matched by any pipeline rule (judge verdicts), and by a kept graph node."""
    vpath = manifest.get("verdicts") or ""
    if not vpath:
        return {}
    kept_rids = {k["rid"] for k in manifest["kept"]}
    matched_any, matched_kept = defaultdict(set), defaultdict(set)
    with open(vpath, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            gid = (row.get("j_gold_id") or "").strip()
            if not gid or row.get("j_cls") == "unmatched":
                continue
            matched_any[row["CELEX"]].add(gid)
            if row["rid"] in kept_rids:
                matched_kept[row["CELEX"]].add(gid)
    out = {}
    for celex in manifest["acts"]:
        src = find_source(celex, sources)
        gold_csv = src.parent.parent / f"{celex}.csv" if src else None
        rows = []
        if gold_csv and gold_csv.is_file():
            with open(gold_csv, encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
        rule_ids = {
            r["gold_id"]
            for r in rows
            if (r.get("rule_type") or "").strip() not in ("", "none")
        }
        out[celex] = {
            "gold_rows": len(rows),
            "gold_rule_rows": len(rule_ids),
            "rule_rows_matched_by_a_pipeline_rule": len(matched_any[celex] & rule_ids),
            "rule_rows_matched_by_a_graph_node": len(matched_kept[celex] & rule_ids),
            "rows_matched_by_a_graph_node": len(matched_kept[celex]),
        }
    return out


def per_act_report(manifest: dict, kept: Counter, gold: dict) -> dict:
    drops = Counter((d["celex"], d["node_type"], d["why"]) for d in manifest["dropped"])
    out: dict[str, dict] = {}
    for celex in manifest["acts"]:
        c = manifest["counts"].get(celex, {})
        types = {}
        for t in (
            "permissions",
            "prohibitions",
            "duties",
            "validity",
            "amendment",
            "link",
        ):
            total = c.get(f"{t}_total", 0)
            if total or kept[(celex, t)]:
                types[t] = {
                    "in_run": total,
                    "in_graph": kept[(celex, t)],
                    "dropped_missing_or_unfound_quote": sum(
                        drops[(celex, t, w)] for w in QUOTE_REASONS
                    ),
                    "dropped_other": {
                        w: n
                        for (a, k, w), n in drops.items()
                        if a == celex and k == t and w not in QUOTE_REASONS
                    },
                }
        rules = ("permissions", "prohibitions", "duties")
        rules_total = sum(c.get(f"{t}_total", 0) for t in rules)
        quote_dropped = sum(
            n
            for (a, k, w), n in drops.items()
            if a == celex and k in rules and w in QUOTE_REASONS
        )
        rules_dropped = sum(c.get(f"{t}_dropped", 0) for t in rules)
        out[celex] = {
            "node_types": types,
            "rules_in_run": rules_total,
            "rules_dropped": rules_dropped,
            "rules_dropped_quote": quote_dropped,
            "rules_dropped_quote_share": round(quote_dropped / rules_total, 4)
            if rules_total
            else None,
            "drop_reasons": {
                k.split(":", 1)[1]: v
                for k, v in c.items()
                if k.startswith("rules_dropped:")
            },
            "not_written": {k: v for k, v in c.items() if "not_written" in k},
            "gold": gold.get(celex, {}),
        }
    return out


def totals(acts: dict) -> dict:
    t = Counter()
    for a in acts.values():
        t["rules_in_run"] += a["rules_in_run"]
        t["rules_dropped"] += a["rules_dropped"]
        t["rules_dropped_quote"] += a["rules_dropped_quote"]
        for k, v in a["gold"].items():
            t[f"gold:{k}"] += v
        for k, v in a["not_written"].items():
            t[k] += v
        for k, v in a["drop_reasons"].items():
            t[f"rules_dropped:{k}"] += v
    out = dict(t)
    n = t["rules_in_run"]
    out["rules_dropped_share"] = round(t["rules_dropped"] / n, 4) if n else None
    out["rules_dropped_quote_share"] = (
        round(t["rules_dropped_quote"] / n, 4) if n else None
    )
    rr = t["gold:gold_rule_rows"]
    if rr:
        out["agreement_rule_rows_any_pipeline_rule"] = round(
            t["gold:rule_rows_matched_by_a_pipeline_rule"] / rr, 4
        )
        out["agreement_rule_rows_graph"] = round(
            t["gold:rule_rows_matched_by_a_graph_node"] / rr, 4
        )
    return out


# --------------------------------------------------------------------------------------------- main
def run_check(
    build: Path,
    sources: list[Path],
    reasoner: bool = True,
    floors: dict[str, float] | None = None,
) -> dict:
    manifest, pipe = load_build(build)
    base_iri = manifest.get("base_iri") or DEFAULT_BASE_IRI
    eo = namespaces(base_iri)["eo"]
    problems: dict[str, list[str]] = {
        "accepted_unchanged": check_accepted_unchanged(manifest)
    }
    accepted = load_accepted(manifest)
    problems["no_new_accepted_triples"] = check_no_new_accepted_triples(pipe, accepted)
    problems["quotes_verbatim"], kept = check_quotes(pipe, eo, sources)
    problems["shacl"], shacl = check_shacl(accepted, pipe, base_iri)
    hermit = {"skipped": True}
    if reasoner:
        hermit = reasoner_check(accepted + pipe)
        if hermit.get("available") is not True:
            raise CheckError(f"HermiT not available: {hermit.get('reason')}")
        problems["hermit"] = (
            []
            if hermit.get("consistent") is True
            else ["HermiT: accepted + pipeline is not consistent"]
        )
    acts = per_act_report(manifest, kept, gold_counts(manifest, sources))
    tot = totals(acts)
    if floors:
        problems["floors"] = check_floors(tot, floors)
    report = {
        "build": str(build),
        "run": manifest["run"],
        "passed": not any(problems.values()),
        "checks": {
            k: {"passed": not v, "problems": v[:50], "n_problems": len(v)}
            for k, v in problems.items()
        },
        "shacl": shacl,
        "hermit": {
            k: v
            for k, v in hermit.items()
            if k in ("available", "consistent", "skipped")
        },
        "triples": {"accepted": len(accepted), "pipeline": len(pipe)},
        "totals": tot,
        "floors": floors or {},
        "acts": acts,
        "entity_conflicts": len(manifest.get("entity_conflicts") or []),
        "limit": "A verbatim quote proves a node is grounded in the act, not that it is right; rightness rests on "
        "the scorer agreement numbers. Floors are checked only when --floors is given.",
    }
    (Path(build) / REPORT).write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="ontology_build.graph_check", description=__doc__.split("\n")[0]
    )
    ap.add_argument("--build", required=True, help="build folder of pipeline_graph")
    ap.add_argument(
        "--sources", required=True, nargs="+", help="folders with <CELEX>.txt act texts"
    )
    ap.add_argument(
        "--no-reasoner", action="store_true", help="skip HermiT (never for a proof)"
    )
    ap.add_argument(
        "--floors", default=None, help="JSON file of floors to check (percent)"
    )
    a = ap.parse_args(argv)
    try:
        rep = run_check(
            Path(a.build),
            [Path(s) for s in a.sources],
            reasoner=not a.no_reasoner,
            floors=load_floors(Path(a.floors)) if a.floors else None,
        )
    except (CheckError, FileNotFoundError, json.JSONDecodeError) as e:
        _say(f"graph_check could not run: {e}")
        return 2
    for name, c in rep["checks"].items():
        detail = f" ({c['n_problems']}): {c['problems'][:3]}" if c["problems"] else ""
        _say(f"{'PASS' if c['passed'] else 'FAIL'} {name}{detail}")
    _say(
        json.dumps(
            {"totals": rep["totals"], "shacl": rep["shacl"], "hermit": rep["hermit"]},
            indent=1,
        )
    )
    _say("RESULT: " + ("PASS" if rep["passed"] else "FAIL"))
    return 0 if rep["passed"] else 1


def _say(text: str) -> None:
    print(text)  # noqa: T201


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
