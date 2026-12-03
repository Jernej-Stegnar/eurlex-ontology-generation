"""T19 levers adapted from NVIDIA auto-ontology: 3.1a rule quotes, 3.1b verify pass, 3.2 actor resolution,
3.3 relation linking. All passes are off by default and report-only unless asked."""
import json
import sys
from pathlib import Path

import pytest

from eurlex_ontology_generation.agent.extraction import run_chunk
from eurlex_ontology_generation.agent.extraction.tools import _harness_findings
from eurlex_ontology_generation.utils.ontology_normalize import normalize_chunk_ontology
from eurlex_ontology_generation.utils.ontology_schema import build_ontology_model

sys.path.insert(0, str(Path(__file__).parent))
from test_agent_extraction import FakeLLM, cfg, make_act, onto, submit  # noqa: E402

CHUNK2 = "Article 2\n1. Member States shall notify the Commission of the measures by 31 December 2019."
GOOD_QUOTE = "Member States shall notify the Commission of the measures"


# ------------------------------------------------------------------ 3.1a rule quotes
def test_rule_quote_is_off_by_default_and_required_when_on():
    plain = build_ontology_model()
    rule_model = plain.model_fields["rights_model"].annotation.model_fields["duties"].annotation.__args__[0]
    assert "quote" not in rule_model.model_fields
    quoted = build_ontology_model(None, (), rule_quote=True)
    o = onto()
    with pytest.raises(Exception):                         # quote is required once the flag is on
        quoted.model_validate(o)
    o["rights_model"]["duties"][0]["quote"] = GOOD_QUOTE
    assert quoted.model_validate(o).model_dump()["rights_model"]["duties"][0]["quote"] == GOOD_QUOTE


def test_normalize_keeps_rule_quote_only_when_present():
    o = onto()
    o["rights_model"]["duties"][0]["quote"] = GOOD_QUOTE
    out, _ = normalize_chunk_ontology(o)
    assert out["rights_model"]["duties"][0]["quote"] == GOOD_QUOTE
    plain, _ = normalize_chunk_ontology(onto())
    assert "quote" not in plain["rights_model"]["duties"][0]


def test_harness_flags_short_or_unanchored_rule_quotes_only():
    o = onto()
    assert not [f for f in _harness_findings(o, CHUNK2) if f["code"] == "rule_quote"]     # no quote key: silent
    o["rights_model"]["duties"][0]["quote"] = GOOD_QUOTE.upper()                         # case/space-insensitive
    assert not [f for f in _harness_findings(o, CHUNK2) if f["code"] == "rule_quote"]
    o["rights_model"]["duties"][0]["quote"] = "Member States shall notify"               # < 6 words
    assert [f for f in _harness_findings(o, CHUNK2) if f["code"] == "rule_quote"]
    o["rights_model"]["duties"][0]["quote"] = "Member States shall inform the Council of the measures"
    assert [f for f in _harness_findings(o, CHUNK2) if f["code"] == "rule_quote"]


def test_agent_with_rule_quote_bounces_an_unanchored_quote(tmp_path):
    good = onto()
    good["rights_model"]["duties"][0]["quote"] = GOOD_QUOTE
    bad = json.loads(json.dumps(good))
    bad["rights_model"]["duties"][0]["quote"] = "Member States shall inform the Council of everything"
    llm = FakeLLM([submit(bad)], default=submit(good))
    res = run_chunk(make_act(), "32099L0001_2", cfg(tmp_path, llm, rule_quote=True))
    second = "\n".join(m["content"] for m in llm.calls[1]["messages"] if m.get("role") == "tool")
    assert "rule_quote" in second
    assert res.normalized["rights_model"]["duties"][0]["quote"] == GOOD_QUOTE
