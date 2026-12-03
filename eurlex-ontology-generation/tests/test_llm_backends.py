"""Tests for the pluggable LLM backends against a local mock HTTP server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from pydantic import BaseModel

from eurlex_ontology_generation.utils import llm_client
from eurlex_ontology_generation.utils.llm_client import embed_texts, inline_refs, llm_chat


class Answer(BaseModel):
    label: str
    score: int


class _Handler(BaseHTTPRequestHandler):
    calls: list = []
    fail_next: list = []          # status codes to return before succeeding
    reject_json_schema = False
    reject_output_format = False
    submit_arguments = '{"rules": []}'

    def log_message(self, *args):  # silence
        pass

    def _send(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.calls.append({"path": self.path, "body": body, "headers": dict(self.headers)})
        if self.fail_next:
            return self._send(self.fail_next.pop(0), {"error": "try again"})
        if self.path == "/v1/chat/completions" and body.get("tools"):
            # first turn: call read_chunk; once a tool result is in the history: submit
            if any(m.get("role") == "tool" for m in body["messages"]):
                call = {"id": "call_2", "type": "function",
                        "function": {"name": "submit", "arguments": self.submit_arguments}}
            else:
                call = {"id": "call_1", "type": "function",
                        "function": {"name": "read_chunk", "arguments": '{"chunk_id": "X_1"}'}}
            return self._send(200, {"choices": [{"message": {"role": "assistant", "content": None,
                                                             "tool_calls": [call]},
                                                 "finish_reason": "tool_calls"}],
                                    "usage": {"prompt_tokens": 20, "completion_tokens": 4,
                                              "prompt_cache_hit_tokens": 12, "prompt_cache_miss_tokens": 8}})
        if self.path == "/v1/chat/completions":
            rf = body.get("response_format", {})
            if rf.get("type") == "json_schema" and self.reject_json_schema:
                return self._send(400, {"error": "response_format json_schema not supported"})
            return self._send(200, {"choices": [{"message": {"content": '{"label": "ok", "score": 3}'},
                                                 "finish_reason": "stop"}],
                                    "usage": {"prompt_tokens": 11, "completion_tokens": 5}})
        if self.path == "/v1/embeddings":
            data = [{"index": i, "embedding": [float(i), 1.0]} for i, _ in enumerate(body["input"])]
            return self._send(200, {"data": list(reversed(data))})
        if self.path == "/v1/messages":
            fmt = (body.get("output_config") or {}).get("format")
            if fmt and self.reject_output_format:
                return self._send(400, {"type": "error", "error": {"type": "invalid_request_error",
                                                                   "message": "output_config.format.schema: bad"}})
            if body.get("tools"):
                has_result = any(isinstance(m["content"], list) and any(b.get("type") == "tool_result"
                                                                        for b in m["content"])
                                 for m in body["messages"] if m["role"] == "user")
                content = ([{"type": "tool_use", "id": "toolu_2", "name": "submit", "input": {"rules": []}}]
                           if has_result else
                           [{"type": "thinking", "thinking": "note", "signature": "sig1"},
                            {"type": "text", "text": "Reading."},
                            {"type": "tool_use", "id": "toolu_1", "name": "read_chunk", "input": {"chunk_id": "X_1"}}])
                return self._send(200, _claude_msg(body, content, "tool_use"))
            text = '{"label": "ok", "score": 4}' if fmt else '```json\n{"label": "ok", "score": 5}\n```'
            return self._send(200, _claude_msg(body, [{"type": "text", "text": text}], "end_turn"))
        return self._send(404, {})


def _claude_msg(body, content, stop_reason):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": body["model"], "content": content,
            "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 7, "output_tokens": 2, "cache_creation_input_tokens": 100,
                      "cache_read_input_tokens": 50}}


@pytest.fixture()
def server(monkeypatch):
    _Handler.calls, _Handler.fail_next, _Handler.reject_json_schema = [], [], False
    _Handler.submit_arguments = '{"rules": []}'
    _Handler.reject_output_format = False
    llm_client._FORMAT_DOWNGRADE.clear()
    llm_client._CLAUDE_SCHEMA_REJECTED.clear()
    llm_client._SPENT.clear()
    monkeypatch.delenv("LLM_USAGE_LOG", raising=False)
    monkeypatch.delenv("LLM_SPEND_CAP_USD", raising=False)
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_openai_compatible_structured_output(server, monkeypatch):
    monkeypatch.setenv("TEST_KEY", "sk-test")
    backend = {"provider": "openai_compatible", "base_url": f"{server}/v1", "api_key_env": "TEST_KEY"}
    r = llm_chat(backend, "some-model", "sys", "user", 0.1, schema_model=Answer, seed=7, max_tokens=50)
    assert Answer.model_validate_json(r.content).score == 3
    assert (r.prompt_tokens, r.output_tokens, r.done_reason) == (11, 5, "stop")
    call = _Handler.calls[0]
    assert {k.lower(): v for k, v in call["headers"].items()}["authorization"] == "Bearer sk-test"
    assert call["body"]["response_format"]["type"] == "json_schema"
    assert "$ref" not in json.dumps(call["body"]["response_format"])
    assert call["body"]["seed"] == 7 and call["body"]["max_tokens"] == 50


def test_openai_compatible_falls_back_when_schema_rejected(server):
    _Handler.reject_json_schema = True
    backend = {"provider": "openai_compatible", "base_url": f"{server}/v1"}
    llm_chat(backend, "m", "s", "u", 0.0, schema_model=Answer)
    assert [c["body"].get("response_format", {}).get("type") for c in _Handler.calls] == ["json_schema", "json_object"]
    llm_chat(backend, "m", "s", "u", 0.0, schema_model=Answer)        # remembered: no second rejection
    assert _Handler.calls[-1]["body"]["response_format"]["type"] == "json_object"


def test_retries_on_rate_limit(server):
    _Handler.fail_next = [429, 503]
    backend = {"provider": "openai_compatible", "base_url": f"{server}/v1", "max_retries": 3}
    r = llm_chat(backend, "m", "s", "u", 0.0, json_mode=True)
    assert r.content and len(_Handler.calls) == 3


def test_no_retry_on_client_error(server):
    _Handler.fail_next = [401]
    backend = {"provider": "openai_compatible", "base_url": f"{server}/v1"}
    with pytest.raises(Exception, match="401"):
        llm_chat(backend, "m", "s", "u", 0.0)
    assert len(_Handler.calls) == 1


# ------------------------------------------------------------ Claude backend
def _claude_backend(server, monkeypatch, **extra):
    monkeypatch.setenv("ANTHROPIC_TEST_KEY", "ak-test")
    return {"provider": "anthropic", "base_url": server, "api_key_env": "ANTHROPIC_TEST_KEY",
            "thinking": {"type": "between_tools"}, "effort": "medium", "max_retries": 2, **extra}


def test_claude_structured_output(server, monkeypatch):
    backend = _claude_backend(server, monkeypatch)
    r = llm_chat(backend, "claude-sonnet-5-5", "sys", "user", 0.1, schema_model=Answer, seed=7, max_tokens=50)
    assert Answer.model_validate_json(r.content).score == 4
    assert (r.prompt_tokens, r.output_tokens, r.done_reason) == (157, 2, "stop")   # 7 + 100 written + 50 read
    call = _Handler.calls[0]
    body = call["body"]
    assert "temperature" not in body and "seed" not in body                       # not accepted by the API
    assert body["thinking"] == {"type": "between_tools"} and body["max_tokens"] == 50
    assert body["output_config"]["effort"] == "medium"
    schema = body["output_config"]["format"]["schema"]
    assert body["output_config"]["format"]["type"] == "json_schema" and schema["additionalProperties"] is False
    assert "$ref" not in json.dumps(schema) and "default" not in json.dumps(schema)
    assert body["system"] == [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]
    assert "cache_control" not in body                                             # single calls: system only
    assert {k.lower(): v for k, v in call["headers"].items()}["authorization"] == "Bearer ak-test"   # SDK 2.x


def test_claude_schema_rejected_falls_back_to_prompt(server, monkeypatch):
    _Handler.reject_output_format = True
    backend = _claude_backend(server, monkeypatch, prompt_cache=False)
    r = llm_chat(backend, "claude-x", "sys", "user", 0.0, schema_model=Answer)
    assert Answer.model_validate_json(r.content).score == 5                       # ```json fence stripped
    assert ["format" in (c["body"].get("output_config") or {}) for c in _Handler.calls] == [True, False]
    assert "JSON Schema" in _Handler.calls[1]["body"]["system"][0]["text"]
    assert "cache_control" not in _Handler.calls[1]["body"]["system"][0]
    llm_chat(backend, "claude-x", "sys", "user", 0.0, schema_model=Answer)         # remembered per schema
    assert len(_Handler.calls) == 3 and "format" not in (_Handler.calls[2]["body"].get("output_config") or {})

    class Other(BaseModel):
        name: str
    _Handler.reject_output_format = False
    llm_chat(backend, "claude-x", "sys", "user", 0.0, schema_model=Other)          # another schema is still tried
    assert "format" in _Handler.calls[3]["body"]["output_config"]


def test_claude_retries_rate_limit(server, monkeypatch):
    _Handler.fail_next = [429]
    r = llm_chat(_claude_backend(server, monkeypatch), "claude-x", "s", "u", 0.0, json_mode=True)
    assert r.content and len(_Handler.calls) == 2


def test_claude_usage_ledger_and_spend_cap(server, monkeypatch, tmp_path):
    from eurlex_ontology_generation.utils.llm_pricing import ledger_cost

    ledger = tmp_path / "llm_usage.jsonl"
    monkeypatch.setenv("LLM_USAGE_LOG", str(ledger))
    backend = _claude_backend(server, monkeypatch)
    llm_chat(backend, "claude-sonnet-5-5", "s", "u", 0.0, schema_model=Answer)
    row = json.loads(ledger.read_text().splitlines()[0])
    assert (row["input"], row["cache_write"], row["cache_read"], row["output"]) == (7, 100, 50, 2)
    tot = ledger_cost(ledger)
    assert tot["calls"] == 1 and tot["usd"] == pytest.approx((7 * 2 + 100 * 2.5 + 50 * 0.1 + 2 * 10) / 1e6)
    monkeypatch.setenv("LLM_SPEND_CAP_USD", "0.0001")
    with pytest.raises(llm_client.SpendCapReached):
        llm_chat(backend, "claude-sonnet-5-5", "s", "u", 0.0, schema_model=Answer)   # 0.000289 >= cap
    assert len(_Handler.calls) == 1


def test_claude_tool_round_trip_and_forced_submit(server, monkeypatch):
    from eurlex_ontology_generation.utils.llm_client import llm_chat_messages

    backend = _claude_backend(server, monkeypatch)
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
    t1 = llm_chat_messages(backend, "claude-sonnet-5-5", messages, tools=TOOLS, temperature=0.1, seed=42,
                           max_tokens=99)
    assert t1.done_reason == "tool_calls" and [c.name for c in t1.tool_calls] == ["read_chunk"]
    assert t1.tool_calls[0].args == {"chunk_id": "X_1"} and t1.content == "Reading."
    assert (t1.prompt_tokens, t1.cache_hit_tokens) == (157, 50)
    body = _Handler.calls[0]["body"]
    assert body["tools"][0] == {"name": "read_chunk", "description": "read",
                                "input_schema": TOOLS[0]["function"]["parameters"]}
    assert body["tool_choice"] == {"type": "auto"} and body["cache_control"] == {"type": "ephemeral"}
    assert body["system"][0]["text"] == "sys" and body["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "go"}]}]
    assert "seed" not in body and "temperature" not in body

    # last turns of an episode: the loop forces submit; Claude gets auto + a system notice instead
    forced = {"type": "function", "function": {"name": "submit"}}
    messages += [t1.message, {"role": "tool", "tool_call_id": "toolu_1", "content": "chunk text"}]
    t2 = llm_chat_messages(backend, "claude-sonnet-5-5", messages, tools=TOOLS, tool_choice=forced)
    assert [c.name for c in t2.tool_calls] == ["submit"] and t2.tool_calls[0].args == {"rules": []}
    sent = _Handler.calls[1]["body"]
    assert sent["tool_choice"] == {"type": "auto"}
    assert sent["messages"][1] == {"role": "assistant", "content": [                 # replayed unchanged
        {"type": "thinking", "thinking": "note", "signature": "sig1"}, {"type": "text", "text": "Reading."},
        {"type": "tool_use", "id": "toolu_1", "name": "read_chunk", "input": {"chunk_id": "X_1"}}]}
    assert sent["messages"][2] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "chunk text"}]}
    assert sent["messages"][3]["role"] == "system" and "submit" in sent["messages"][3]["content"]

    # the next request re-sends that notice before t2's turn, so the history stays append-only
    messages += [t2.message, {"role": "tool", "tool_call_id": "toolu_2", "content": "ACCEPTED"}]
    llm_chat_messages(backend, "claude-sonnet-5-5", messages, tools=TOOLS, tool_choice=forced)
    third = _Handler.calls[2]["body"]["messages"]
    assert [m["role"] for m in third] == ["user", "assistant", "user", "system", "assistant", "user", "system"]
    assert third[:4] == sent["messages"]


def test_claude_missing_key_is_a_clear_error():
    backend = {"provider": "anthropic", "api_key_env": "DEFINITELY_UNSET_VAR"}
    with pytest.raises(RuntimeError, match="DEFINITELY_UNSET_VAR"):
        llm_chat(backend, "claude-x", "s", "u", 0.0)


def test_claude_schema_keeps_supported_keywords_only():
    from eurlex_ontology_generation.utils.llm_client import claude_schema
    from eurlex_ontology_generation.utils.ontology_schema import build_ontology_model

    s = claude_schema(inline_refs(build_ontology_model().model_json_schema()))
    text = json.dumps(s)
    assert '"default"' not in text and '"minimum"' not in text

    def objects(n):
        if isinstance(n, dict):
            if n.get("type") == "object":
                yield n
            for k, v in n.items():
                if k == "properties":
                    for pv in v.values():
                        yield from objects(pv)
                else:
                    yield from objects(v)
        elif isinstance(n, list):
            for v in n:
                yield from objects(v)
    objs = list(objects(s))
    assert objs and all(o["additionalProperties"] is False for o in objs)
    assert "default" in s["properties"] or True      # a property may be *named* default; only keywords go


def test_make_api_env_claude(tmp_path, monkeypatch):
    import runpy
    import shutil
    import sys
    from pathlib import Path

    import yaml

    project = Path(__file__).resolve().parents[1]
    shutil.copytree(project / "conf" / "base", tmp_path / "conf" / "base")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["make_api_env.py", "--env", "api_claude", "--backend", "claude",
                                      "--model", "claude-sonnet-5-5"])
    runpy.run_path(str(project / "scripts" / "make_api_env.py"), run_name="__main__")
    out = tmp_path / "conf" / "api_claude"
    prof = yaml.safe_load((out / "globals.yml").read_text(encoding="utf-8"))["llm_backends"]["claude"]
    assert prof["provider"] == "anthropic" and prof["thinking"] == {"type": "between_tools"}
    for name, ref in [("parameters_ontology_generation.yml", "  llm_backend: ${globals:llm_backends.claude}"),
                      ("parameters_ontology_agent.yml", "  llm_backend: ${globals:llm_backends.claude}"),
                      ("parameters_ontology_merge_partition.yml", "    llm_backend: ${globals:llm_backends.claude}")]:
        text = (out / name).read_text(encoding="utf-8")
        assert ref in text and "api.deepseek.com" not in text and "claude-sonnet-5-5" in text
        yaml.safe_load(text)


def test_missing_key_is_a_clear_error():
    backend = {"provider": "openai_compatible", "base_url": "http://127.0.0.1:9/v1", "api_key_env": "DEFINITELY_UNSET_VAR"}
    with pytest.raises(RuntimeError, match="DEFINITELY_UNSET_VAR"):
        llm_chat(backend, "m", "s", "u", 0.0)


def test_embeddings_openai_compatible_keeps_order(server):
    vecs = embed_texts({"provider": "openai_compatible", "base_url": f"{server}/v1"}, "emb", ["a", "b", "c"])
    assert [v[0] for v in vecs] == [0.0, 1.0, 2.0]


def test_ollama_path_unchanged(monkeypatch):
    import ollama

    seen = {}

    def fake_chat(model, messages, options, format):
        seen.update(model=model, options=options, format=format)
        return {"message": {"content": "{}"}, "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1}

    monkeypatch.setattr(ollama, "chat", fake_chat)
    r = llm_chat({"provider": "ollama"}, "qwen2.5:3b", "s", "u", 0.1, json_mode=True, num_ctx=4096, seed=1)
    assert r.done_reason == "stop" and seen["format"] == "json"
    assert seen["options"] == {"temperature": 0.1, "seed": 1, "num_ctx": 4096}
    llm_chat({}, "m", "s", "u", 0.0, schema_model=Answer)                 # default provider is ollama
    assert seen["format"]["properties"]["label"]["type"] == "string"


def test_unknown_provider():
    with pytest.raises(ValueError, match="Unknown"):
        llm_chat({"provider": "nope"}, "m", "s", "u", 0.0)


def test_inline_refs_resolves_nested_models():
    from eurlex_ontology_generation.utils.ontology_schema import build_ontology_model

    schema = inline_refs(build_ontology_model().model_json_schema())
    text = json.dumps(schema)
    assert "$ref" not in text and "$defs" not in text and "EUInstitution" in text


# ------------------------------------------------- llm_chat_messages (agent)
TOOLS = [
    {"type": "function", "function": {"name": "read_chunk", "description": "read",
                                      "parameters": {"type": "object", "properties": {"chunk_id": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "submit", "description": "submit",
                                      "parameters": {"type": "object", "properties": {"rules": {"type": "array"}}}}},
]


def test_chat_messages_tool_round_trip(server, monkeypatch):
    from eurlex_ontology_generation.utils.llm_client import llm_chat_messages

    monkeypatch.setenv("TEST_KEY", "sk-test")
    backend = {"provider": "openai_compatible", "base_url": f"{server}/v1", "api_key_env": "TEST_KEY",
               "extra_body": {"thinking": {"type": "disabled"}}}
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]

    t1 = llm_chat_messages(backend, "m", messages, tools=TOOLS, temperature=0.1, seed=42, max_tokens=99)
    assert t1.done_reason == "tool_calls" and [c.name for c in t1.tool_calls] == ["read_chunk"]
    assert t1.tool_calls[0].args == {"chunk_id": "X_1"} and t1.tool_calls[0].parse_error is None
    assert (t1.prompt_tokens, t1.output_tokens, t1.cache_hit_tokens) == (20, 4, 12)
    assert t1.message == {"role": "assistant", "content": "", "tool_calls": t1.message["tool_calls"]}
    body = _Handler.calls[0]["body"]
    assert body["tools"] == TOOLS and body["tool_choice"] == "auto"
    assert body["seed"] == 42 and body["max_tokens"] == 99 and body["thinking"] == {"type": "disabled"}
    assert "response_format" not in body

    messages += [t1.message, {"role": "tool", "tool_call_id": t1.tool_calls[0].id, "content": "chunk text"}]
    t2 = llm_chat_messages(backend, "m", messages, tools=TOOLS,
                           tool_choice={"type": "function", "function": {"name": "submit"}})
    assert [c.name for c in t2.tool_calls] == ["submit"] and t2.tool_calls[0].args == {"rules": []}
    sent = _Handler.calls[1]["body"]
    assert sent["messages"][2]["tool_calls"][0]["id"] == "call_1"        # history sent back intact
    assert sent["tool_choice"]["function"]["name"] == "submit"


def test_chat_messages_bad_arguments_are_reported_not_raised(server):
    from eurlex_ontology_generation.utils.llm_client import llm_chat_messages

    _Handler.submit_arguments = '{"rules": [ broken'
    backend = {"provider": "openai_compatible", "base_url": f"{server}/v1"}
    msgs = [{"role": "user", "content": "go"}, {"role": "assistant", "content": "", "tool_calls": []},
            {"role": "tool", "tool_call_id": "call_1", "content": "x"}]
    turn = llm_chat_messages(backend, "m", msgs, tools=TOOLS)
    call = turn.tool_calls[0]
    assert call.args is None and "invalid JSON" in call.parse_error and call.arguments.startswith('{"rules"')


def test_chat_messages_without_tools_and_retries(server):
    from eurlex_ontology_generation.utils.llm_client import llm_chat_messages

    _Handler.fail_next = [429]
    backend = {"provider": "openai_compatible", "base_url": f"{server}/v1", "max_retries": 2}
    turn = llm_chat_messages(backend, "m", [{"role": "user", "content": "hi"}])
    assert turn.tool_calls == [] and turn.content and turn.cache_hit_tokens == 0
    assert len(_Handler.calls) == 2 and "tools" not in _Handler.calls[-1]["body"]


def test_chat_messages_other_providers_not_supported():
    from eurlex_ontology_generation.utils.llm_client import llm_chat_messages

    for backend in ({}, {"provider": "ollama"}):
        with pytest.raises(NotImplementedError):
            llm_chat_messages(backend, "m", [{"role": "user", "content": "x"}])
