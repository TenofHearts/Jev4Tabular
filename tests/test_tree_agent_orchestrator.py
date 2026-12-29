import json
import time
from types import SimpleNamespace

import pytest

from jev_tabular.backends.tree_agent.orchestrator import run_agent
from jev_tabular.backends.tree_agent.tools import dispatch, schemas
from jev_tabular.config import AgentConfig, load_config
from jev_tabular.errors import PredictionValidationError


@pytest.mark.parametrize("protocol", ["chat_completions", "responses"])
def test_client_tools(protocol, monkeypatch):
    pytest.importorskip("openai")
    import httpx

    from jev_tabular.backends.tree_agent.client import AgentBackend

    cfg = load_config("configs/tree-agent-smoke.yaml")
    cfg.api.protocol = protocol
    monkeypatch.setenv(cfg.credential_env, "dummy")
    client = AgentBackend(cfg.api, cfg.credential_env)
    requests = []

    def reply(request):
        body = json.loads(request.content)
        requests.append(body)
        name = "inspect_dataset" if len(requests) < 3 else "submit_model"
        fn = {"name": name, "arguments": "{}"}
        result = {"id": "r", "model": "snapshot", "created": 1}
        if protocol == "responses":
            result.update(
                output=[{"type": "function_call", "call_id": "c", **fn}],
                usage={
                    "input_tokens": 4,
                    "output_tokens": 5,
                    "output_tokens_details": {"reasoning_tokens": 2},
                },
            )
        else:
            result.update(
                choices=[
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "tool_calls": [{"type": "function", "id": "c", "function": fn}],
                        },
                    }
                ],
                usage={
                    "prompt_tokens": 4,
                    "completion_tokens": 5,
                    "completion_tokens_details": {"reasoning_tokens": 2},
                },
            )
        return httpx.Response(200, json=result)

    client.client = client.client.with_options(
        http_client=httpx.Client(transport=httpx.MockTransport(reply))
    )
    try:
        client.resolve()
        box = SimpleNamespace(
            config=cfg.agent, tool=lambda *args: (True, "ok"), export=lambda seconds: b"done"
        )
        trace = []
        assert run_agent(client, box, {}, trace, time.monotonic() + 10, None) == b"done"
        assert requests[-1]["model"] == "snapshot"
        assert trace[-1]["request"]["usage"]["reasoning_tokens"] == 2
        if protocol == "responses":
            assert requests[-1]["input"][-1]["type"] == "function_call_output"
        else:
            assert requests[-1]["messages"][-1]["role"] == "tool"
    finally:
        client.close()


def test_budget_and_disabled_python():
    box = SimpleNamespace(config=AgentConfig(max_turns=1, allow_python_tool=False))
    backend = SimpleNamespace(max_input_tokens=60000, turn=lambda *args: ([], {}))
    trace = []
    with pytest.raises(PredictionValidationError, match="turn budget"):
        run_agent(backend, box, {}, trace, time.monotonic() + 10, None)
    assert len(trace) == 1
    with pytest.raises(PredictionValidationError, match="wall-clock"):
        run_agent(backend, box, {}, [], time.monotonic() - 1, None)
    for name, args in [
        ("run_python", "{}"),
        ("_predict", "{}"),
        ("evaluate_cv", '{"factory":"abc"}'),
    ]:
        assert not dispatch(box, schemas(False), name, args, 1)[0]


def test_large_agent_context_and_complete_turn_eviction():
    from dataclasses import replace

    cfg = load_config("configs/tree-agent-smoke.yaml")
    assert replace(cfg, max_input_tokens=200000).max_input_tokens == 200000
    assert replace(cfg, max_input_tokens=4096).max_question_tokens > 4096
    calls = []

    def turn(history, tools, timeout):
        calls.append(len(history))
        if len(calls) == 1:
            history.append({"role": "assistant", "reasoning_content": "r" * 20000})
            return [("id", "run_python", json.dumps({"code": "x" * 20000}))], {}
        return [("id2", "submit_model", "{}")], {}

    backend = SimpleNamespace(settings=cfg.api, max_input_tokens=4096, turn=turn)
    box = SimpleNamespace(
        config=cfg.agent, tool=lambda *args: (True, "ok"), export=lambda timeout: b"done"
    )
    assert run_agent(backend, box, {}, [], time.monotonic() + 10, None) == b"done"
    assert calls == [2, 2]


@pytest.mark.parametrize("protocol", ["responses", "chat_completions"])
def test_empty_response(protocol, monkeypatch):
    pytest.importorskip("openai")
    from jev_tabular.backends.tree_agent.client import AgentBackend

    cfg = load_config("configs/tree-agent-smoke.yaml")
    cfg.api.protocol = protocol
    cfg.api.options = {}
    monkeypatch.setenv(cfg.credential_env, "dummy")
    client = AgentBackend(cfg.api, cfg.credential_env)

    def reply(**kwargs):
        assert "include" not in kwargs
        return SimpleNamespace(output=None, choices=[])

    api = client.client.responses if protocol == "responses" else client.client.chat.completions
    monkeypatch.setattr(api, "create", reply)
    try:
        with pytest.raises(PredictionValidationError, match="has no"):
            client.turn([], [], 1)
    finally:
        client.close()


@pytest.mark.parametrize("protocol", ["responses", "chat_completions"])
def test_request_blocked_retries_then_succeeds(protocol, monkeypatch):
    pytest.importorskip("openai")
    import httpx

    from jev_tabular.backends.tree_agent import client as client_mod

    monkeypatch.setattr(client_mod.time, "sleep", lambda _: None)
    cfg = load_config("configs/tree-agent-smoke.yaml")
    cfg.api.protocol = protocol
    cfg.api.retries = 3
    monkeypatch.setenv(cfg.credential_env, "dummy")
    client = client_mod.AgentBackend(cfg.api, cfg.credential_env)
    attempts = []

    def reply(request):
        attempts.append(json.loads(request.content))
        if len(attempts) <= 2:
            return httpx.Response(400, json={"error": {"message": "Request blocked."}})
        fn = {"name": "inspect_dataset", "arguments": "{}"}
        result = {"id": "r", "model": "snapshot", "created": 1}
        if protocol == "responses":
            result.update(
                output=[{"type": "function_call", "call_id": "c", **fn}],
                usage={"input_tokens": 4, "output_tokens": 5},
            )
        else:
            result.update(
                choices=[
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "tool_calls": [{"type": "function", "id": "c", "function": fn}],
                        },
                    }
                ],
                usage={"prompt_tokens": 4, "completion_tokens": 5},
            )
        return httpx.Response(200, json=result)

    client.client = client.client.with_options(
        http_client=httpx.Client(transport=httpx.MockTransport(reply))
    )
    history = [{"role": "user", "content": "hi"}]
    try:
        calls, record = client.turn(history, schemas(False)[:1], 30)
        assert len(attempts) == 3
        assert len(calls) == 1 and calls[0][1] == "inspect_dataset"
        assert len(history) == 2
        assert record["model"] == "snapshot"
    finally:
        client.close()


def test_request_blocked_exhausted_is_non_fatal_and_other_400_is_fatal(monkeypatch):
    pytest.importorskip("openai")
    import httpx

    from jev_tabular.backends.tree_agent import client as client_mod
    from jev_tabular.errors import BackendError, blocks_run

    monkeypatch.setattr(client_mod.time, "sleep", lambda _: None)
    cfg = load_config("configs/tree-agent-smoke.yaml")
    cfg.api.retries = 2
    monkeypatch.setenv(cfg.credential_env, "dummy")

    for message, expected_attempts, expected_fatal in (
        ("Request blocked.", 3, False),
        ("Invalid tool schema", 1, True),
    ):
        client = client_mod.AgentBackend(cfg.api, cfg.credential_env)
        attempts = 0

        def reply(request, msg=message):
            nonlocal attempts
            attempts += 1
            return httpx.Response(400, json={"error": {"message": msg}})

        client.client = client.client.with_options(
            http_client=httpx.Client(transport=httpx.MockTransport(reply))
        )
        try:
            with pytest.raises(BackendError) as info:
                client.turn([{"role": "user", "content": "hi"}], schemas(False)[:1], 30)
            assert attempts == expected_attempts
            assert info.value.status == 400
            assert info.value.fatal is expected_fatal
            assert blocks_run(info.value) is expected_fatal
        finally:
            client.close()
