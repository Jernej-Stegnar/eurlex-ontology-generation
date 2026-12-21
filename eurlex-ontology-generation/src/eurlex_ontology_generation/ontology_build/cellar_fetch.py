"""Pull one act's Cellar facts from the public Cellar SPARQL endpoint (stdlib only, no key, free).

Port of the T6 puller (runs/2026-11-24_t6-cdm/cellar_facts.py), so the T16 statement step can fill its cache for
the acts of a new run. Output format = that puller's ``facts_<CELEX>.json``: work IRI, direct properties, incoming
links and one owl:Axiom per annotated link or date. ``ontology_build.cellar.extract`` reads it.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

EP = "https://publications.europa.eu/webapi/rdf/sparql"
CDM = "http://publications.europa.eu/ontology/cdm#"
ANN = "http://publications.europa.eu/ontology/annotation#"


def sparql(q: str) -> list[dict]:
    data = urllib.parse.urlencode({"query": q}).encode()
    req = urllib.request.Request(
        EP,
        data=data,
        headers={
            "Accept": "application/sparql-results+json",
            "User-Agent": "research-client/0.1",
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)["results"]["bindings"]
        except Exception as e:  # noqa: BLE001 - retried, then raised
            print("retry", attempt, e, file=sys.stderr)  # noqa: T201
            time.sleep(5)
    raise RuntimeError("Cellar SPARQL failed")


def _v(b: dict, k: str):
    return b[k]["value"] if k in b else None


def _work_of(celex: str) -> str | None:
    rows = sparql(f'''PREFIX cdm: <{CDM}>
SELECT ?w WHERE {{ ?w cdm:resource_legal_id_celex ?c . FILTER(str(?c)="{celex}") }}''')
    return _v(rows[0], "w") if rows else None


def _celex_of(iris: list[str]) -> dict[str, str]:
    out = {}
    for i in range(0, len(iris), 60):
        vals = " ".join(f"<{x}>" for x in iris[i : i + 60])
        rows = sparql(f"""PREFIX cdm: <{CDM}>
SELECT ?x ?c WHERE {{ VALUES ?x {{ {vals} }} OPTIONAL {{ ?x cdm:resource_legal_id_celex ?c }} }}""")
        out.update({_v(r, "x"): _v(r, "c") for r in rows if _v(r, "c")})
    return out


def fetch_facts(celex: str) -> dict:
    w = _work_of(celex)
    if not w:
        raise LookupError(f"no Cellar work for {celex}")
    direct = sparql(f"SELECT ?p ?o WHERE {{ <{w}> ?p ?o }}")
    incoming = sparql(f'''SELECT ?s ?p WHERE {{ ?s ?p <{w}> .
  FILTER(STRSTARTS(STR(?p), "{CDM}resource_legal") || STRSTARTS(STR(?p), "{CDM}work_")) }}''')
    axioms = sparql(f'''PREFIX owl: <http://www.w3.org/2002/07/owl#>
SELECT ?ax ?src ?prop ?tgt ?ap ?av WHERE {{
  ?ax owl:annotatedSource ?src ; owl:annotatedProperty ?prop ; owl:annotatedTarget ?tgt .
  FILTER(?src = <{w}> || ?tgt = <{w}>)
  OPTIONAL {{ ?ax ?ap ?av . FILTER(STRSTARTS(STR(?ap), "{ANN}")) }} }}''')
    parts = sparql(f"""PREFIX cdm: <{CDM}>
SELECT ?p ?x WHERE {{ ?x ?p <{w}> . FILTER(?p IN (cdm:work_is_part_of_work, cdm:resource_legal_is_part_of)) }} LIMIT 50""")
    iris = {
        _v(r, "o")
        for r in direct
        if r["o"]["type"] == "uri" and "/resource/cellar/" in r["o"]["value"]
    }
    iris |= {_v(r, "s") for r in incoming}
    iris |= {_v(r, x) for r in axioms for x in ("src", "tgt")}
    cx = _celex_of(sorted(i for i in iris if i))
    ax: dict[str, dict] = {}
    for r in axioms:
        a = ax.setdefault(
            _v(r, "ax"),
            {
                "src": cx.get(_v(r, "src"), _v(r, "src")),
                "prop": _v(r, "prop").replace(CDM, "cdm:"),
                "tgt": cx.get(_v(r, "tgt"), _v(r, "tgt")),
                "ann": {},
            },
        )
        if _v(r, "ap"):
            a["ann"].setdefault(_v(r, "ap").replace(ANN, "ann:"), []).append(
                _v(r, "av")
            )
    return {
        "celex": celex,
        "work": w,
        "direct": [
            {"p": _v(r, "p").replace(CDM, "cdm:"), "o": cx.get(_v(r, "o"), _v(r, "o"))}
            for r in direct
            if _v(r, "p").startswith(CDM)
        ],
        "incoming": [
            {"s": cx.get(_v(r, "s"), _v(r, "s")), "p": _v(r, "p").replace(CDM, "cdm:")}
            for r in incoming
        ],
        "axioms": list(ax.values()),
        "parts": [{"p": _v(r, "p"), "x": _v(r, "x")} for r in parts],
    }


def cached_facts(celex: str, cache_dir: str | Path, fetch: bool = False) -> dict | None:
    """``facts_<CELEX>.json`` from the cache; when missing, pulled and cached only if ``fetch``, else None."""
    p = Path(cache_dir) / f"facts_{celex}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    if not fetch:
        return None
    f = fetch_facts(celex)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(f, indent=1, ensure_ascii=False), encoding="utf-8")
    return f
