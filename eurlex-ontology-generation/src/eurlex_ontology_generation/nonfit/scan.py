"""Run the non-fit detectors over a run folder and write the log.

    uv run python -m eurlex_ontology_generation.nonfit.scan <run_dir> --name <run name> --out <dir>

A run folder is a project folder or a run archive with
``data/04_feature/ontology_{candidates,reviews,revisions}/part_*.csv``. The
chunk's final ontology is taken as the scorer does: the revision if the chunk
was revised, else the candidate (the agent has no revisions, so its
submission). Chunk text comes from the review step's ``text`` column, or the
candidates' if that is missing.

Output: ``<out>/nonfit_log/<CELEX>.jsonl`` (cases with a verbatim quote),
``<out>/hints/<CELEX>.jsonl`` (no quote found: naming hints only) and
``<out>/summary.json``. Records the agent's ``report_nonfit`` tool wrote into the
run's own ``data/04_feature/nonfit_log`` are carried into the output unchanged.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import re
import sys
from pathlib import Path

import pandas as pd

from . import detectors as D
from ..utils.run_tables import FINAL, final_revisions
from .detectors import body_offsets, detect_output, detect_text
from .record import NonFitRecord, read_jsonl, write_jsonl


def _load(run: str, d: str) -> pd.DataFrame:
    fs = sorted(glob.glob(f"{run}/data/04_feature/{d}/part_*.csv"))
    return pd.concat([pd.read_csv(f, dtype=str) for f in fs]).fillna("") if fs else pd.DataFrame()


def _chunk_no(cid: str) -> int:
    m = re.search(r"_(\d+)$", cid)
    return int(m.group(1)) if m else 0


def load_run(run: str, statements=None, read_side_table: bool = True) -> pd.DataFrame:
    """One row per chunk: chunk_id, CELEX, text, ontology (dict or None).

    Statements of the T16 statement step (nonfit/statements.py) live in a side table, never in the run's tables:
    ``<run>/statements.jsonl`` when it exists (``read_side_table``), plus any file(s) given in ``statements``. They
    are appended to the chunk's ``eo_statements`` in memory; rules are not touched."""
    df = _load_tables(run)
    paths = [Path(run, "statements.jsonl")] if read_side_table else []
    paths += [Path(p) for p in ([statements] if isinstance(statements, str | Path) else (statements or []))]
    side = collections.defaultdict(list)
    for p in dict.fromkeys(paths):
        for s in read_statements(p):
            side[s["chunk_id"]].append({k: v for k, v in s.items() if k not in ("chunk_id", "CELEX")})
    if side:
        def merged(cid, onto):
            if cid not in side:
                return onto
            onto = dict(onto) if isinstance(onto, dict) else {}
            onto["eo_statements"] = list(onto.get("eo_statements") or []) + side[cid]
            return onto
        df["ontology"] = [merged(c, o) for c, o in zip(df.chunk_id, df.ontology)]
    return df


def read_statements(path: str | Path) -> list[dict]:
    """A statement step's side table (one JSON statement per line); [] when the file does not exist."""
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_tables(run: str) -> pd.DataFrame:
    cand = _load(run, "ontology_candidates")
    if cand.empty:
        raise FileNotFoundError(f"no ontology_candidates in {run}")
    cand = cand.drop_duplicates("chunk_id", keep="last").set_index("chunk_id")
    rev = final_revisions(_load(run, "ontology_revisions"))
    texts = {}
    for d in ("ontology_reviews", "ontology_revisions", "ontology_candidates"):
        df = _load(run, d)
        if len(df) and "text" in df.columns:
            for cid, t in zip(df.chunk_id, df.text):
                texts.setdefault(cid, t)
    rows = []
    for cid, c in cand.iterrows():
        txt = c.ontology
        if len(rev) and cid in rev.index and rev.loc[cid, FINAL]:
            txt = rev.loc[cid, "ontology"]
        try:
            onto = json.loads(txt) if txt else None
        except json.JSONDecodeError:
            onto = None
        rows.append({"chunk_id": cid, "CELEX": c.CELEX, "text": texts.get(cid, ""), "ontology": onto})
    df = pd.DataFrame(rows)
    df["n"] = df.chunk_id.map(_chunk_no)
    return df.sort_values(["CELEX", "n"]).reset_index(drop=True)


def agent_reports(run: str, name: str) -> list[NonFitRecord]:
    """Records the agent's report_nonfit tool wrote during the run (data/04_feature/nonfit_log),
    so the scan output is the run's complete log. Records of other detectors in those files are
    left out: scan recomputes them."""
    out = []
    for f in sorted(Path(run, "data", "04_feature", "nonfit_log").glob("*.jsonl")):
        for r in read_jsonl(f):
            if r.detector == "report_nonfit":
                r.run = r.run or name
                out.append(r)
    return out


def scan(run: str, name: str) -> list[NonFitRecord]:
    df = load_run(run)
    out: list[NonFitRecord] = []
    for celex, g in df.groupby("CELEX", sort=True):
        body = body_offsets(zip(g.chunk_id, g.text))
        for r in g.itertuples():
            out += detect_output(r.ontology, r.text, run=name, celex=celex, chunk_id=r.chunk_id)
            out += detect_text(r.text, run=name, celex=celex, chunk_id=r.chunk_id, body_from=body[r.chunk_id])
    # only for chunks that are in the run's outputs (a crashed chunk's reports are dropped)
    chunks = set(df.chunk_id)
    out += [r for r in agent_reports(run, name) if r.chunk_id in chunks]
    return out


def summarise(records: list[NonFitRecord]) -> dict:
    by = collections.Counter((r.detector, r.category) for r in records)
    return {
        "records": len(records),
        "anchored": sum(r.anchored for r in records),
        "by_detector": dict(collections.Counter(r.detector for r in records)),
        "by_category": dict(collections.Counter(r.category for r in records)),
        "by_detector_category": {f"{d}/{c}": n for (d, c), n in sorted(by.items())},
        "acts": len({r.CELEX for r in records}),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run")
    ap.add_argument("--name", required=True, help="run name written into each record")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nested-min", type=int, default=D.NESTED_MIN,
                    help="condition markers per sentence for nested_condition (2 strict, 1 any conditional rule)")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    D.NESTED_MIN = a.nested_min
    recs = scan(a.run, a.name)
    out = Path(a.out)
    # Cases need a verbatim quote to be traceable; unanchored ones (mostly model-named
    # legal_patterns) are kept apart as naming hints for the proposal step.
    by_act = collections.defaultdict(lambda: ([], []))
    for r in recs:
        by_act[r.CELEX][0 if r.anchored else 1].append(r)
    for celex, (cases, hints) in by_act.items():
        if cases:
            write_jsonl(cases, out / "nonfit_log" / f"{celex}.jsonl")
        if hints:
            write_jsonl(hints, out / "hints" / f"{celex}.jsonl")
    s = {**summarise(recs), "cases": sum(r.anchored for r in recs), "hints": sum(not r.anchored for r in recs),
         "nested_min": D.NESTED_MIN}
    (out / "summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(s, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
