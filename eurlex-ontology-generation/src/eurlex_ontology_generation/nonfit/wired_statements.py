"""The T16 statement step as a post-step of a sample run.

scripts/run_sample.sh calls this once, after verify + repair (postpass/wired.py) and after the
outputs are archived into the run folder, so it reads the run as the scorer does:

  uv run --no-sync python -m eurlex_ontology_generation.nonfit.wired_statements \
      --project . --env api_claude --run <run folder> --facts-dir <Cellar cache>

The switch is ``statements.enabled`` in conf/<env>/parameters_statements.yml (base when the
env has no copy); off writes nothing. On, nonfit/statements.py writes the side table
``<run>/statements.jsonl`` (the rule tables are never touched) and nonfit/statements_rdf.py
writes ``<run>/statements.ttl`` with the statements as candidate nodes. ``statements.fetch``
lets the step pull acts missing from the cache from the public Cellar endpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kedro.config import OmegaConfigLoader

from .statements import run_step
from .statements_rdf import write_rdf
from .text_statements import append_text_statements


def load_settings(project: str | Path, env: str = "") -> dict:
    """The ``statements`` parameter block of the project's Kedro conf for ``env``."""
    loader = OmegaConfigLoader(
        conf_source=str(Path(project) / "conf"),
        base_env="base",
        default_run_env="local",
        env=env or None,
    )
    return dict(loader["parameters"].get("statements") or {})


def run_wired(
    run: str | Path, facts_dir: str | Path, fetch: bool, from_text: bool = False
) -> dict:
    """Side table + RDF candidates in the run folder; returns the summary. ``from_text``
    (``statements.from_text``) adds the act-text statements after the Cellar ones."""
    run = Path(run)
    summary = run_step(str(run), facts_dir, run, fetch=fetch, name=run.name)
    if from_text:
        summary["from_text"] = append_text_statements(run, run)
    rdf = write_rdf(run / "statements.jsonl", run / "statements.ttl")
    keys = ("acts", "total", "by_construct", "from_text")
    out = {k: summary[k] for k in keys if k in summary}
    out["rdf"] = rdf
    return out


def _say(text: str) -> None:
    print(text)  # noqa: T201


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nonfit.wired_statements")
    ap.add_argument("--project", default=".", help="project folder (conf/)")
    ap.add_argument("--env", default="", help="Kedro env of the run (default: local)")
    ap.add_argument("--run", required=True, help="the archived run folder")
    ap.add_argument("--facts-dir", required=True, help="Cellar cache folder")
    a = ap.parse_args(argv)
    params = load_settings(a.project, a.env)
    if not params.get("enabled"):
        _say("statements.enabled is off: no statements written")
        return 0
    Path(a.facts_dir).mkdir(parents=True, exist_ok=True)
    fetch, from_text = bool(params.get("fetch")), bool(params.get("from_text"))
    _say(json.dumps(run_wired(a.run, a.facts_dir, fetch, from_text), indent=1))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
