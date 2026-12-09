"""Regression tests for Agent execution and runtime filesystem safety."""

import asyncio
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros_agent.agent.react_agent import ConversationMemory, ReActAgent
from ouroboros_agent.core.filesystem import (
    ensure_private_directory,
    prepare_private_file,
    write_private_bytes,
)
from ouroboros_agent.core.tooling import (
    ToolArgumentValidationError,
    validate_tool_arguments,
)


ROOT = Path(__file__).resolve().parents[2]


class FakeMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []

    def model_dump(self):
        calls = []
        for call in self.tool_calls:
            calls.append({
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            })
        return {"role": "assistant", "content": self.content, "tool_calls": calls}


class FakeCompletions:
    def __init__(self, messages):
        self.responses = list(messages)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        message = self.responses.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=None,
        )


def tool_call(identifier, arguments):
    return SimpleNamespace(
        id=identifier,
        function=SimpleNamespace(
            name="validate_smiles",
            arguments=json.dumps(arguments),
        ),
    )


def bare_agent(responses, max_tool_calls=2):
    agent = object.__new__(ReActAgent)
    agent.client = SimpleNamespace(completions=FakeCompletions(responses))
    agent.client = SimpleNamespace(chat=agent.client)
    agent.model = "fake-model"
    agent.temperature = 0
    agent.top_p = 1
    agent.seed = 2026
    agent.max_tokens = None
    agent.request_timeout = None
    agent.max_tool_calls = max_tool_calls
    agent.mode = "fast"
    agent.generation_config = {"replica_num": 2, "steps": 100}
    agent.skill_spec = SimpleNamespace(id="test", allowed_tools={"validate_smiles"})
    agent.tool_strategy = "all"
    agent.evaluation_mode = True
    agent.execution_context = None
    agent.memory = ConversationMemory()
    agent.system_prompt = "test"
    agent.tools = [{
        "type": "function",
        "function": {
            "name": "validate_smiles",
            "description": "Validate",
            "parameters": {
                "type": "object",
                "properties": {"smiles": {"type": "string", "minLength": 1}},
                "required": ["smiles"],
            },
        },
    }]
    agent._all_tools = agent.tools
    agent.last_run_metadata = agent._new_run_metadata()
    return agent


def test_json_schema_validation_rejects_missing_unknown_and_wrong_types():
    schema = {
        "type": "object",
        "properties": {
            "count": {"type": "integer", "minimum": 1},
            "mode": {"type": "string", "enum": ["fast", "deep"]},
        },
        "required": ["count"],
    }
    assert validate_tool_arguments("example", {"count": 1, "mode": "fast"}, schema)

    with pytest.raises(ToolArgumentValidationError) as captured:
        validate_tool_arguments(
            "example",
            {"count": True, "mode": "other", "extra": 1},
            schema,
        )

    message = str(captured.value)
    assert "not of type 'integer'" in message
    assert "not one of" in message
    assert "Additional properties" in message


def test_invalid_agent_arguments_never_reach_tool_handler():
    first = FakeMessage(tool_calls=[tool_call("bad", {})])
    final = FakeMessage(content="Handled invalid input without executing a tool.")
    agent = bare_agent([first, final])
    executed = []
    agent._execute_tool = lambda call, callback=None: executed.append(call.id) or "{}"

    response = agent.chat("validate")

    assert response == "Handled invalid input without executing a tool."
    assert executed == []
    trace = agent.get_last_run_metadata()["tool_trace"]
    assert trace[0]["arguments_valid"] is False
    assert trace[0]["success"] is False


def test_parallel_tool_calls_respect_hard_budget_and_keep_protocol_responses():
    first = FakeMessage(tool_calls=[
        tool_call("one", {"smiles": "CCO"}),
        tool_call("two", {"smiles": "CCN"}),
        tool_call("three", {"smiles": "CCC"}),
    ])
    summary = FakeMessage(content="Budget-limited summary.")
    agent = bare_agent([first, summary], max_tool_calls=2)
    executed = []
    agent._execute_tool = (
        lambda call, callback=None:
        executed.append(call.id) or json.dumps({"valid": True})
    )

    assert agent.chat("validate three molecules") == "Budget-limited summary."
    assert executed == ["one", "two"]

    metadata = agent.get_last_run_metadata()
    assert metadata["tool_call_budget"] == {
        "max": 2,
        "admitted": 2,
        "rejected": 1,
        "exhausted": True,
    }
    assert len(metadata["tool_trace"]) == 3
    assert metadata["tool_trace"][-1]["budget_rejected"] is True

    final_request = agent.client.chat.completions.calls[-1]
    tool_messages = [
        message for message in final_request["messages"]
        if message.get("role") == "tool"
    ]
    assert [message["tool_call_id"] for message in tool_messages] == [
        "one",
        "two",
        "three",
    ]
    rejected = json.loads(tool_messages[-1]["content"])
    assert rejected["error_code"] == "tool_call_budget_exhausted"


def test_internal_mode_continues_past_public_tool_call_budgets():
    call_ids = [f"call-{index}" for index in range(22)]
    first = FakeMessage(tool_calls=[
        tool_call(identifier, {"smiles": "CCO"}) for identifier in call_ids[:-1]
    ])
    second = FakeMessage(tool_calls=[tool_call(call_ids[-1], {"smiles": "CCO"})])
    final = FakeMessage(content="Completed all tool calls.")
    agent = bare_agent([first, second, final])
    agent.set_mode("internal")
    executed = []
    agent._execute_tool = lambda call, callback=None: executed.append(call.id) or '{"valid": true}'

    assert agent.chat("validate the molecules") == "Completed all tool calls."
    assert executed == call_ids
    assert agent.get_last_run_metadata()["tool_call_budget"] == {
        "max": None,
        "admitted": len(call_ids),
        "rejected": 0,
        "exhausted": False,
    }


def test_internal_mode_requires_admin_at_both_chat_endpoints(tmp_path, monkeypatch):
    monkeypatch.setenv("DRUGMINER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DRUGMINER_DB_PATH", str(tmp_path / "runtime.sqlite3"))
    monkeypatch.setenv("DRUGMINER_JOB_STORAGE_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("DRUGMINER_RESULT_STORAGE_DIR", str(tmp_path / "results"))
    module = importlib.import_module("ouroboros_agent.api.routes.agent")
    user = {"id": "regular-user", "role": "user"}

    with pytest.raises(module.HTTPException) as ordinary:
        asyncio.run(module.chat_with_agent(module.ChatRequest(message="test", mode="internal"), user))
    with pytest.raises(module.HTTPException) as streaming:
        asyncio.run(module.chat_with_agent_stream(
            module.StreamChatRequest(message="test", mode="internal"), None, user
        ))

    assert ordinary.value.status_code == 403
    assert streaming.value.status_code == 403
    assert module._resolve_agent_mode("internal", {"role": "admin"}) == "internal"
    assert module._resolve_agent_mode("deep", user) == "deep"


def test_private_runtime_helpers_set_modes_and_reject_symlinks(tmp_path):
    runtime_dir = ensure_private_directory(tmp_path / "runtime")
    payload = runtime_dir / "payload.json"
    prepare_private_file(payload)
    write_private_bytes(payload, b"{}")

    assert runtime_dir.stat().st_mode & 0o777 == 0o700
    assert payload.stat().st_mode & 0o777 == 0o600

    target = tmp_path / "target"
    target.write_text("secret", encoding="utf-8")
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(RuntimeError):
        prepare_private_file(link)


def test_sse_error_event_uses_event_terminating_blank_line():
    source_path = ROOT / "ouroboros_agent" / "api" / "routes" / "agent.py"
    line = next(
        item.strip()
        for item in source_path.read_text(encoding="utf-8").splitlines()
        if "yield f\"data:" in item and "'event': 'error'" in item
    )
    assert line.endswith(r')}\n\n"')


def test_evaluation_endpoint_is_disabled_and_has_dedicated_token(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("DRUGMINER_DB_PATH", str(tmp_path / "runtime.sqlite3"))
    monkeypatch.setenv(
        "DRUGMINER_JOB_STORAGE_DIR",
        str(tmp_path / "jobs"),
    )
    monkeypatch.setenv(
        "DRUGMINER_RESULT_STORAGE_DIR",
        str(tmp_path / "results"),
    )
    module = importlib.import_module("ouroboros_agent.api.routes.agent")
    request = module.EvaluationChatRequest(message="benchmark question")

    monkeypatch.setenv("DRUGMINER_ENABLE_EVALUATION_API", "false")
    with pytest.raises(Exception) as disabled:
        asyncio.run(
            module.evaluate_agent(
                request,
                evaluation_token="x" * 32,
            )
        )
    assert disabled.value.status_code == 404

    monkeypatch.setenv("DRUGMINER_ENABLE_EVALUATION_API", "true")
    monkeypatch.setenv("DRUGMINER_EVALUATION_TOKEN", "a" * 32)
    with pytest.raises(Exception) as forbidden:
        asyncio.run(
            module.evaluate_agent(
                request,
                evaluation_token="b" * 32,
            )
        )
    assert forbidden.value.status_code == 403


def test_source_markers_are_canonicalized_and_unreturned_ids_are_removed():
    agent = object.__new__(ReActAgent)
    agent.last_run_metadata = {
        "citations": [
            {
                "citation_id": "PDB:1M17",
                "title": "EGFR structure",
                "url": "https://example.test/1m17",
            },
            {
                "citation_id": "PMID:12345",
                "title": "Evidence paper",
                "url": "https://example.test/12345",
            },
        ]
    }

    normalized = agent._finalize_response(
        "Supported [[pdb:1m17]]; invented [[PDB:9ZZZ]]."
    )
    assert "[[PDB:1M17]]" in normalized
    assert "9ZZZ" not in normalized
    assert "Sources consulted" not in normalized

    appended = agent._finalize_response("No explicit source marker.")
    assert "Sources consulted" in appended
    assert "[[PDB:1M17]]" in appended
    assert "[[PMID:12345]]" in appended
def test_completion_options_preserve_provider_extra_body():
    agent = object.__new__(ReActAgent)
    agent.model = "deepseek-v4-flash"
    agent.temperature = 0
    agent.top_p = 1
    agent.seed = None
    agent.max_tokens = None
    agent.extra_body = {"thinking": {"type": "disabled"}}
    agent.tools = []

    options = agent._completion_options(
        [{"role": "user", "content": "test"}],
        include_tools=True,
    )

    assert options["extra_body"] == {
        "thinking": {"type": "disabled"}
    }
    assert options["tool_choice"] == "auto"
