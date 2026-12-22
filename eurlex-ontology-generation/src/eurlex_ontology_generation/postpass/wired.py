"""Verify + repair as a post-step of a sample run, in place (T19 lever 3.1b, wired).

scripts/run_sample.sh calls this once, after the batches (the last revision round, or the
agent's final submit) and before the merge and the archive:

  uv run --no-sync python -m eurlex_ontology_generation.postpass.wired \
      --project . --env api_claude --report <run folder>/postpass

The switch is ``postpass.repair`` in conf/<env>/parameters_postpass.yml; off leaves every file
as the pipeline wrote it. On, the verify pass (verify_rules.py) reads each rule back against
its chunk and the repair pass (repair_rules.py) adds the conditions it says the rule leaves
out. Both passes are used unchanged; no rule is added, dropped or reordered, so the scorer's
rule ids hold.

Where the result goes: each repaired ontology replaces the ontology in the row it was read
from. For a pipeline run that is the chunk's latest-round revision row, which the merge and
scripts/export_scorer_run.py (the scorer's view) read. For an agent run it is the candidate
row, which the scorer reads; the agent's normalized revision row, which the merge reads, is
not repaired.

Kept in the report folder: verify_rules.csv, repair_rules.csv, before.jsonl (the ontologies
as they were, so the step can be undone), applied.jsonl, cache.jsonl, postpass.json. The
calls go into the run's own usage ledger (LLM_USAGE_LOG) and stop at its cap
(LLM_SPEND_CAP_USD). Nothing is written to the run unless both passes finish. A second call
skips the chunks it already repaired.

A stored run, without the project's conf (a $0 check: a cache miss stops it):

  ... postpass.wired --run <run copy> --report <folder> --backend-run <run with conf_env> \
      --cache <cache.jsonl> --cache-only [--final scorer]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from kedro.config import OmegaConfigLoader

from ..utils.llm_client import SpendCapReached
from ..utils.run_tables import FINAL, final_revisions
from . import relations as L
from . import repair_rules as R
from . import verify_rules as V
from .common import CacheMiss, JsonCache, claude_backend, load_env_file, load_run

FEATURE = Path("data") / "04_feature"
SOURCE_DIR = {"revision": "ontology_revisions", "candidate": "ontology_candidates"}


@dataclass
class Settings:
    backend: dict
    model: str
    final: str = "latest"  # which revision row is final: common.load_run
    cache_path: str | Path | None = None  # default: <report>/cache.jsonl
    cache_only: bool = False  # a cache miss raises instead of calling the model
    repair: bool = True  # verify + repair (postpass.repair)
    exceptions: bool = False  # exception links (postpass.exceptions), after the repair
    embed_url: str = ""  # Ollama base URL of all-minilm, proposes exception targets


def _sha(onto: dict) -> str:
    text = json.dumps(onto, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _append_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_report(path: Path, rows: pd.DataFrame, redone: set[str]) -> None:
    """This call's rows, plus an earlier call's rows for the chunks this call skipped."""
    if path.exists():
        old = pd.read_csv(path, dtype=str).fillna("")
        old = old[~old.chunk_id.isin(redone)]
        rows = pd.concat([old, rows.astype(str)], ignore_index=True)
    if len(rows):
        rows.to_csv(path, index=False, encoding="utf-8")


def write_in_place(
    run: str | Path, new: dict[str, dict], sources: dict[str, str], final: str
) -> None:
    """Put each repaired ontology back into the row it was read from: the chunk's final
    revision row (source "revision") or its candidate row (source "candidate")."""
    for source, folder in SOURCE_DIR.items():
        ids = {cid for cid in new if sources[cid] == source}
        if not ids:
            continue
        for f in sorted((Path(run) / FEATURE / folder).glob("part_*.csv")):
            df = pd.read_csv(f, dtype=str, keep_default_na=False, encoding="utf-8")
            if source == "revision":
                pick = final_revisions(df.assign(_row=range(len(df))), final)
                rows = {c: int(pick.loc[c, "_row"]) for c in ids & set(pick.index)}
                rows = {c: i for c, i in rows.items() if pick.loc[c, FINAL]}
            else:
                last = df.reset_index().drop_duplicates("chunk_id", keep="last")
                at = dict(zip(last.chunk_id, last["index"]))
                rows = {c: int(at[c]) for c in ids & set(at)}
            if not rows:
                continue
            col = df.columns.get_loc("ontology")
            for cid, i in rows.items():
                df.iloc[i, col] = json.dumps(new[cid], ensure_ascii=False)
            df.to_csv(f, index=False, encoding="utf-8")


def run_postpass(run: str | Path, report: str | Path, cfg: Settings) -> dict:
    """Verify, repair, then write: the run's tables change only after both passes finished."""
    run, report = Path(run), Path(report)
    report.mkdir(parents=True, exist_ok=True)
    cache_file = cfg.cache_path or report / "cache.jsonl"
    cache = JsonCache(cache_file, read_only=cfg.cache_only)
    chunks = load_run(run, cfg.final)
    applied = {r["chunk_id"]: r["sha"] for r in _read_jsonl(report / "applied.jsonl")}
    todo = [
        c
        for c in chunks
        if c.ontology is not None and applied.get(c.chunk_id) != _sha(c.ontology)
    ]
    redone = {c.chunk_id for c in todo}

    checks = V.verify_run(todo, cfg.backend, cfg.model, cache)
    vrows = pd.DataFrame(V.as_rows(checks))
    new, repairs = {}, []
    if len(vrows):
        # The repair reads the verdicts as the derived driver does, from CSV text, so its
        # requests (and their cache keys) are the same as for a derived run.
        buf = io.StringIO()
        vrows.to_csv(buf, index=False)
        buf.seek(0)
        found = pd.read_csv(buf, dtype=str).fillna("").to_dict("records")
        new, repairs = R.repair_run(todo, found, cfg.backend, cfg.model, cache)
    rrows = pd.DataFrame(R.as_rows(repairs))

    _write_report(report / "verify_rules.csv", vrows, redone)
    _write_report(report / "repair_rules.csv", rrows, redone)
    before = [
        {"chunk_id": c.chunk_id, "source": c.source, "ontology": c.ontology}
        for c in todo
        if c.chunk_id in new
    ]
    _append_jsonl(report / "before.jsonl", before)
    write_in_place(run, new, {c.chunk_id: c.source for c in todo}, cfg.final)
    _append_jsonl(
        report / "applied.jsonl",
        [{"chunk_id": cid, "sha": _sha(onto)} for cid, onto in new.items()],
    )

    summary = {
        "pass": "verify + repair",
        "verify_prompt": V.PROMPT_VERSION,
        "repair_prompt": R.PROMPT_VERSION,
        "model": cfg.model,
        "final": cfg.final,
        "chunks": len(chunks),
        "chunks_checked": len(todo),
        "rules": len(vrows),
        "verdicts": vrows.verdict.value_counts().to_dict() if len(vrows) else {},
        "rules_flagged": len(rrows),
        "status": rrows.status.value_counts().to_dict() if len(rrows) else {},
        "constraints_added": sum(len(r.added) for r in repairs),
        "objects_widened": sum(1 for r in repairs if r.new_object),
        "rejected": sum(len(r.rejected) for r in repairs),
        "chunks_changed": len(new),
    }
    (report / "postpass.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def run_exceptions(run: str | Path, report: str | Path, cfg: Settings) -> dict:
    """Exception links (T5 model, postpass/relations.py) on the run's final rules; rules are not changed.

    Writes ``exception_links.csv`` (source, target = rule ids; the graph builder reads it with
    ``--exceptions``) and ``exceptions.json``. Rules are placed by their verbatim quote."""
    report = Path(report)
    report.mkdir(parents=True, exist_ok=True)
    cache = JsonCache(
        cfg.cache_path or report / "cache.jsonl", read_only=cfg.cache_only
    )
    embed = {"provider": "ollama", "base_url": cfg.embed_url} if cfg.embed_url else {}
    rep = L.link_run(load_run(run, cfg.final), cfg.backend, cfg.model, cache, embed)
    cols = ["source", "target", "relation", "how", "reason"]
    pd.DataFrame([vars(lk) for lk in rep.links], columns=cols).to_csv(
        report / "exception_links.csv", index=False, encoding="utf-8"
    )
    summary = {
        "pass": "exception links",
        "prompt": L.PROMPT_VERSION,
        "model": cfg.model,
        "rules": len(rep.located),
        "exception_candidates": len(rep.candidates),
        "links": len(rep.links),
        "unrelated_verdicts": rep.unrelated,
        "external_derogations": len(rep.external),
    }
    (report / "exceptions.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def load_settings(project: str | Path, env: str = "") -> dict:
    """The ``postpass`` parameter block of the project's Kedro conf for ``env``."""
    loader = OmegaConfigLoader(
        conf_source=str(Path(project) / "conf"),
        base_env="base",
        default_run_env="local",
        env=env or None,
    )
    return dict(loader["parameters"].get("postpass") or {})


def _switches(params: dict) -> dict:
    """The post-step switches of a ``postpass`` parameter block; exceptions are off unless set."""
    return {
        "repair": bool(params.get("repair")),
        "exceptions": bool(params.get("exceptions")),
        "embed_url": str(params.get("exceptions_embed_url") or ""),
    }


def _run(run: str | Path, report: Path, cfg: Settings) -> dict:
    """Repair (its summary is the output, as before), then exception links when switched on."""
    summary = run_postpass(run, report, cfg) if cfg.repair else {}
    if cfg.exceptions:
        summary["exceptions"] = run_exceptions(run, report, cfg)
    return summary


def _say(text: str) -> None:
    print(text)  # noqa: T201


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="postpass.wired")
    ap.add_argument("--project", default=".", help="project folder (conf/, data/)")
    ap.add_argument("--env", default="", help="Kedro env of the run (default: local)")
    ap.add_argument("--report", required=True, help="folder for reports and the cache")
    ap.add_argument("--run", default="", help="a stored run instead of the project")
    ap.add_argument("--final", default="latest", choices=["latest", "scorer"])
    ap.add_argument("--cache", default="", help="answer cache (default: in --report)")
    ap.add_argument("--cache-only", action="store_true", help="a cache miss stops it")
    ap.add_argument(
        "--backend-run",
        default="",
        help="take the Claude backend from this run's conf_env instead of the project's "
        "conf (a stored run); the step is then on",
    )
    ap.add_argument("--model", default="", help="default: postpass.model")
    ap.add_argument("--env-file", default="", help="KEY=value file with the API key")
    ap.add_argument(
        "--exceptions", action="store_true", help="stored run: also link exceptions"
    )
    ap.add_argument(
        "--no-repair", action="store_true", help="stored run: skip verify + repair"
    )
    ap.add_argument(
        "--embed-url", default="", help="stored run: Ollama URL for all-minilm"
    )
    a = ap.parse_args(argv)

    if a.backend_run:
        backend, model = claude_backend(a.backend_run), a.model or "claude-sonnet-5-5"
        switches = {
            "repair": not a.no_repair,
            "exceptions": a.exceptions,
            "embed_url": a.embed_url,
        }
    else:
        own = Path(a.project) / "conf" / a.env / "parameters_postpass.yml"
        if a.env and a.env != "local" and not own.is_file():
            # Kedro would fall back to conf/base: an API run would verify on the local model
            _say(f"{own} is missing: write the env again with scripts/make_api_env.py")
            return 2
        params = load_settings(a.project, a.env)
        switches = _switches(params)
        if not (switches["repair"] or switches["exceptions"]):
            _say(
                "postpass.repair and postpass.exceptions are off: outputs left as the pipeline wrote them"
            )
            return 0
        backend, model = dict(params["llm_backend"]), a.model or params["model"]

    load_env_file(a.env_file or os.environ.get("ANTHROPIC_ENV_FILE"))
    report = Path(a.report)
    report.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("LLM_USAGE_LOG", str(report / "llm_usage.jsonl"))
    cfg = Settings(backend, model, a.final, a.cache or None, a.cache_only, **switches)
    try:
        summary = _run(a.run or a.project, report, cfg)
    except (SpendCapReached, CacheMiss) as stop:
        _say(f"post-step stopped, outputs left as the pipeline wrote them: {stop}")
        return 1
    _say(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
