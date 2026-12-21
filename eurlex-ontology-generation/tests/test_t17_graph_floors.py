"""graph_check --floors: floors pass, miss, or cannot be checked; no flag checks no floor."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eurlex_ontology_generation.ontology_build import graph_check as gc

EXIT_CANNOT_RUN = 2
TOTALS = {"agreement_rule_rows_graph": 0.782, "rules_dropped_quote_share": 0.0}


def write(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "floors.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_floors_met_give_no_problem():
    floors = {
        "min_rule_rows_with_graph_node_pct": 70,
        "max_rules_dropped_quote_pct": 10,
    }
    assert gc.check_floors(TOTALS, floors) == []


def test_floor_above_the_measure_is_a_problem():
    problems = gc.check_floors(TOTALS, {"min_rule_rows_with_graph_node_pct": 80})
    assert len(problems) == 1
    assert "78.2%" in problems[0]


def test_max_floor_below_the_measure_is_a_problem():
    tot = dict(TOTALS, rules_dropped_quote_share=0.12)
    assert len(gc.check_floors(tot, {"max_rules_dropped_quote_pct": 10})) == 1


def test_floor_on_an_absent_measure_cannot_be_checked():
    with pytest.raises(gc.CheckError):
        gc.check_floors({}, {"min_rule_rows_with_graph_node_pct": 70})


@pytest.mark.parametrize(
    "data", [{}, [], {"min_agreement": 70}, {"max_rules_dropped_quote_pct": "10"}]
)
def test_bad_floors_file_cannot_be_checked(tmp_path: Path, data: object):
    with pytest.raises(gc.CheckError):
        gc.load_floors(write(tmp_path, data))


def test_main_passes_floors_and_fails_on_a_missed_floor(tmp_path: Path, monkeypatch):
    seen = {}

    def fake_run_check(build, sources, reasoner=True, floors=None):
        seen["floors"] = floors
        problems = gc.check_floors(TOTALS, floors) if floors else []
        return {
            "passed": not problems,
            "checks": {
                "floors": {
                    "passed": not problems,
                    "problems": problems,
                    "n_problems": len(problems),
                }
            },
            "totals": TOTALS,
            "shacl": {},
            "hermit": {},
        }

    monkeypatch.setattr(gc, "run_check", fake_run_check)
    base = ["--build", str(tmp_path), "--sources", str(tmp_path)]
    assert gc.main(base) == 0
    assert seen["floors"] is None
    ok = write(tmp_path, {"min_rule_rows_with_graph_node_pct": 70})
    assert gc.main([*base, "--floors", str(ok)]) == 0
    assert seen["floors"] == {"min_rule_rows_with_graph_node_pct": 70}
    high = write(tmp_path, {"min_rule_rows_with_graph_node_pct": 90})
    assert gc.main([*base, "--floors", str(high)]) == 1
    bad = write(tmp_path, {"unknown": 1})
    assert gc.main([*base, "--floors", str(bad)]) == EXIT_CANNOT_RUN
