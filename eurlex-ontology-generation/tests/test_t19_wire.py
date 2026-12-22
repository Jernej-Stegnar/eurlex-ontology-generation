"""T19 wired post-step (postpass/wired.py): verify + repair on a finished run, in place.

Off leaves every file as it was; on puts the repaired ontology where the scorer (through
scripts/export_scorer_run.py) and the merge read it. The model is a fake in every test.
"""

import importlib.util
import json
import re
import runpy
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

from eurlex_ontology_generation.postpass import repair_rules as R
from eurlex_ontology_generation.postpass import verify_rules as V
from eurlex_ontology_generation.postpass import wired as W
from eurlex_ontology_generation.postpass.common import (
    CacheMiss,
    iter_rules,
    load_run,
)
from eurlex_ontology_generation.utils.llm_client import LLMResult, SpendCapReached

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from test_agent_extraction import onto  # noqa: E402

CELEX = "32099L0001"
PIPE, AGENT, PLAIN = f"{CELEX}_1", f"{CELEX}_2", f"{CELEX}_3"
TEXT = (
    "Article 2 Notification 1. Member States shall notify the Commission of the "
    "measures by 31 December 2019. 2. Member States may publish the measures."
)
FEATURE = Path("data") / "04_feature"
OFF = "postpass:\n  repair: false\n  model: m\n  llm_backend:\n    provider: ollama\n"


def _rule(label, action="notify"):
    return {
        "action": action,
        "action_label": label,
        "party": "MemberState",
        "asset": "Measure",
        "action_object": "the measures",
        "provision": "article",
        "constraints": [],
    }


def _onto(labels, marker=""):
    o = onto()
    o["rights_model"] = {
        "permissions": [_rule("publish_measures", "publish")],
        "prohibitions": [],
        "duties": [_rule(label) for label in labels],
    }
    o["marker"] = marker
    return o


def _project(tmp_path: Path, local_conf: str = "") -> Path:
    """A project folder with the real conf/base and a finished run in data/04_feature:
    a pipeline chunk (rounds 1 and 2), an agent chunk and a chunk with nothing to repair."""
    project = tmp_path / "project"
    shutil.copytree(ROOT / "conf" / "base", project / "conf" / "base")
    (project / "conf" / "local").mkdir()
    if local_conf:
        local = project / "conf" / "local" / "parameters_postpass.yml"
        local.write_text(local_conf, encoding="utf-8")
    for d in ("ontology_candidates", "ontology_revisions", "ontology_reviews"):
        (project / FEATURE / d).mkdir(parents=True)
    ids = [PIPE, AGENT, PLAIN]
    cand = {
        PIPE: _onto(["notify_measures"], "candidate"),
        AGENT: _onto(["notify_measures"], "submitted"),
        PLAIN: _onto(["report_measures"], "candidate"),
    }
    base = {"batch_id": 0, "CELEX": CELEX}
    pd.DataFrame(
        [{**base, "chunk_id": i, "ontology": json.dumps(cand[i])} for i in ids]
    ).to_csv(project / FEATURE / "ontology_candidates" / "part_000.csv", index=False)
    rev = [
        (PIPE, 1, _onto(["notify_measures"], "round 1"), "revised"),
        (AGENT, 1, _onto(["notify_measures"], "normalized"), "agent_final"),
        (PLAIN, 1, _onto(["report_measures"], "round 1"), "revised"),
        (PIPE, 2, _onto(["notify_measures"], "round 2"), "skipped_not_required"),
    ]
    pd.DataFrame(
        [
            {
                **base,
                "chunk_id": i,
                "round": n,
                "text": TEXT,
                "ontology": json.dumps(o),
                "revision_status": s,
                "approved_in_round": "",
            }
            for i, n, o, s in rev
        ]
    ).to_csv(project / FEATURE / "ontology_revisions" / "part_000.csv", index=False)
    reviews = [{**base, "chunk_id": i, "round": 1, "text": TEXT} for i in ids]
    pd.DataFrame(reviews).to_csv(
        project / FEATURE / "ontology_reviews" / "part_000.csv", index=False
    )
    return project


def _digest(folder: Path) -> dict:
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    return {str(p.relative_to(folder)): p.read_bytes() for p in files}


def _numbered(prompt: str) -> list[tuple[int, str]]:
    """(number, rule line plus its FINDING line) for each rule in a pass's prompt."""
    rules = prompt.split("RULES:\n", 1)[1]
    parts = re.split(r"(?m)^(\d+)\. ", rules)[1:]
    return [(int(n), body) for n, body in zip(parts[::2], parts[1::2])]


@pytest.fixture
def model(monkeypatch):
    """A fake model: the verifier misses the deadline on every notify rule, the repair
    adds it. Returns the list of calls made."""
    calls = []

    def verify(backend, name, system, prompt, *a, **kw):
        calls.append("verify")
        verdicts = [
            {
                "number": n,
                "verdict": "supported",
                "slots": dict.fromkeys(V.SLOTS, "supported"),
                "omits": "by 31 December 2019" if "notify_measures" in body else "",
            }
            for n, body in _numbered(prompt)
        ]
        return LLMResult(json.dumps({"verdicts": verdicts}), "stop", 10, 10)

    def repair(backend, name, system, prompt, *a, **kw):
        calls.append("repair")
        deadline = {
            "left_operand": "dateTime",
            "operator": "lteq",
            "right_operand": "31 December 2019",
            "unit": "",
        }
        patches = [
            {"number": n, "add_constraints": [deadline], "action_object": ""}
            for n, body in _numbered(prompt)
            if "FINDING:" in body
        ]
        return LLMResult(json.dumps({"patches": patches}), "stop", 10, 10)

    monkeypatch.setattr(V, "llm_chat", verify)
    monkeypatch.setattr(R, "llm_chat", repair)
    monkeypatch.delenv("LLM_USAGE_LOG", raising=False)
    return calls


def _deadlines(o: dict) -> list:
    return [c["right_operand"] for c in o["rights_model"]["duties"][0]["constraints"]]


def _labels(o: dict) -> list:
    return [r["action_label"] for _, _, _, r in iter_rules(o)]


def test_off_leaves_every_file_untouched(tmp_path, model):
    project = _project(tmp_path, OFF)
    before = _digest(project)
    report = tmp_path / "run" / "postpass"
    assert W.main(["--project", str(project), "--report", str(report)]) == 0
    assert _digest(project) == before and not report.exists() and model == []


def test_on_repairs_where_the_scorer_and_the_merge_read(tmp_path, model):
    project = _project(tmp_path)
    report = tmp_path / "run" / "postpass"
    repaired, everything = {PIPE, AGENT}, {PIPE, AGENT, PLAIN}
    before = {c.chunk_id: c for c in load_run(project)}
    assert [before[i].source for i in (PIPE, AGENT, PLAIN)] == [
        "revision",
        "candidate",
        "revision",
    ]
    assert W.main(["--project", str(project), "--report", str(report)]) == 0

    rev = pd.read_csv(project / FEATURE / "ontology_revisions" / "part_000.csv")
    cand = pd.read_csv(project / FEATURE / "ontology_candidates" / "part_000.csv")
    rows = rev.to_dict("records")
    rev_of = {(r["chunk_id"], r["round"]): json.loads(r["ontology"]) for r in rows}
    cand_of = {r.chunk_id: json.loads(r.ontology) for _, r in cand.iterrows()}
    # pipeline chunk: only the latest round, which the merge and the scorer export read
    assert rev_of[(PIPE, 2)]["marker"] == "round 2"
    assert _deadlines(rev_of[(PIPE, 2)]) == ["2019-12-31"]
    assert _deadlines(rev_of[(PIPE, 1)]) == [] and _deadlines(cand_of[PIPE]) == []
    # agent chunk: the submitted ontology (scored), not the normalized revision row
    assert _deadlines(cand_of[AGENT]) == ["2019-12-31"]
    assert _deadlines(rev_of[(AGENT, 1)]) == []
    assert list(rev.revision_status) == [
        "revised",
        "agent_final",
        "revised",
        "skipped_not_required",
    ]
    # nothing found, nothing changed; rules keep their order, so rule ids hold
    assert rev_of[(PLAIN, 1)] == before[PLAIN].ontology
    after = {c.chunk_id: c for c in load_run(project)}
    assert all(_labels(after[i].ontology) == _labels(before[i].ontology) for i in after)

    # the scorer's view (frozen rule on the exported folder) is the repaired ontology
    spec = importlib.util.spec_from_file_location(
        "export_scorer_run", ROOT / "scripts" / "export_scorer_run.py"
    )
    export = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export)
    export.export_run(project, tmp_path / "scored")
    scored = {c.chunk_id: c.ontology for c in load_run(tmp_path / "scored", "scorer")}
    assert scored == {i: c.ontology for i, c in after.items()}
    assert _deadlines(scored[PIPE]) == _deadlines(scored[AGENT]) == ["2019-12-31"]

    # reports, and the ontologies as they were
    summary = json.loads((report / "postpass.json").read_text(encoding="utf-8"))
    assert summary["constraints_added"] == summary["chunks_changed"] == len(repaired)
    assert set(pd.read_csv(report / "verify_rules.csv").chunk_id) == everything
    assert set(pd.read_csv(report / "repair_rules.csv").status) == {"repaired"}
    kept = [json.loads(x) for x in (report / "before.jsonl").read_text().splitlines()]
    assert {k["chunk_id"]: k["ontology"] for k in kept} == {
        PIPE: before[PIPE].ontology,
        AGENT: before[AGENT].ontology,
    }

    # a second call repairs nothing twice: no new call for the repaired chunks
    done, files = list(model), _digest(project / "data")
    assert W.main(["--project", str(project), "--report", str(report)]) == 0
    assert model == done and _digest(project / "data") == files
    assert set(pd.read_csv(report / "verify_rules.csv").chunk_id) == everything


def test_exceptions_are_off_by_default_and_on_they_only_write_a_links_report(
    tmp_path, model
):
    assert W._switches({"repair": True}) == {
        "repair": True,
        "exceptions": False,
        "embed_url": "",
    }
    project = _project(
        tmp_path, OFF.replace("repair: false", "repair: false\n  exceptions: true")
    )
    before = _digest(project / "data")
    report = tmp_path / "run" / "postpass"
    assert W.main(["--project", str(project), "--report", str(report)]) == 0
    # rules untouched, no repair
    assert _digest(project / "data") == before and model == []
    links = pd.read_csv(report / "exception_links.csv")
    assert list(links.columns) == ["source", "target", "relation", "how", "reason"]
    rules_in_run = sum(1 for c in load_run(project) for _ in iter_rules(c.ontology))
    summary = json.loads((report / "exceptions.json").read_text(encoding="utf-8"))
    assert summary["rules"] == rules_in_run


def test_spend_cap_stops_before_anything_is_written(tmp_path, model, monkeypatch):
    project = _project(tmp_path)
    before = _digest(project / "data")

    def capped(*a, **kw):
        raise SpendCapReached("LLM spend 1.00 USD reached the cap")

    monkeypatch.setattr(R, "llm_chat", capped)
    report = tmp_path / "run" / "postpass"
    assert W.main(["--project", str(project), "--report", str(report)]) == 1
    assert _digest(project / "data") == before
    assert not (report / "applied.jsonl").exists()


def test_scorer_rule_reads_and_writes_the_candidate_of_a_carried_revision(
    tmp_path, model
):
    """A run scored on the raw folder: the frozen scorer reads the candidate when the last
    revision row is not "revised", whatever ontology that row carries."""
    project = _project(tmp_path)
    assert [c.source for c in load_run(project, "scorer")] == [
        "candidate",
        "candidate",
        "revision",
    ]
    cfg = W.Settings({}, "m", final="scorer", cache_only=True)
    with pytest.raises(CacheMiss):
        W.run_postpass(project, tmp_path / "report", cfg)
    assert model == []

    W.run_postpass(project, tmp_path / "report", W.Settings({}, "m", final="scorer"))
    scored = {c.chunk_id: c.ontology for c in load_run(project, "scorer")}
    assert scored[PIPE]["marker"] == "candidate"
    assert _deadlines(scored[PIPE]) == ["2019-12-31"]
    latest = {c.chunk_id: c.ontology for c in load_run(project)}
    assert latest[PIPE]["marker"] == "round 2" and _deadlines(latest[PIPE]) == []


def test_api_env_carries_the_switch_and_the_api_backend(tmp_path, monkeypatch, model):
    project = _project(tmp_path)
    monkeypatch.chdir(project)
    argv = ["make_api_env.py", "--env", "api_claude", "--backend", "claude"]
    monkeypatch.setattr(sys, "argv", [*argv, "--model", "claude-sonnet-5-5"])
    runpy.run_path(str(ROOT / "scripts" / "make_api_env.py"), run_name="__main__")
    params = W.load_settings(project, "api_claude")
    assert params["repair"] is True and params["model"] == "claude-sonnet-5-5"
    assert params["llm_backend"]["provider"] == "anthropic"
    assert W.load_settings(project)["llm_backend"]["provider"] == "ollama"

    # an env written before the step existed would verify on the base (local) model
    (project / "conf" / "api_claude" / "parameters_postpass.yml").unlink()
    before = _digest(project / "data")
    args = ["--project", str(project), "--env", "api_claude"]
    refused = W.main([*args, "--report", str(tmp_path / "report")])
    assert refused not in (0, 1) and _digest(project / "data") == before and model == []


def test_driver_runs_the_step_before_the_merge_and_the_archive():
    driver = (ROOT / "scripts" / "run_sample.sh").read_text(encoding="utf-8")
    step = driver.index("eurlex_ontology_generation.postpass.wired")
    assert step < driver.index("scripts/run_ontology_merge.py")
    assert step < driver.index("# Archive outputs")
    assert driver.index("run_ontology_batches.py") < step
