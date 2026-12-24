import sys
import json
from types import ModuleType

import pytest

from ai_in_loop import config as config_module
from ai_in_loop import llm as llm_module
from ai_in_loop import tools as tools_module
from ai_in_loop.personality_tests import BFI44


class _FlakyStructuredLLM:
    def __init__(self, results):
        self.results = iter(results)
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        result = next(self.results)
        if isinstance(result, Exception):
            raise result
        return result


class _RecordingLLM:
    def __init__(self):
        self.calls = []

    def with_structured_output(self, schema, **kwargs):
        self.calls.append((schema, kwargs))
        return object()


class _RawMessage:
    def __init__(self, content):
        self.content = content


def test_structured_output_retries_a_parsing_failure(monkeypatch):
    parsed = object()
    structured_llm = _FlakyStructuredLLM(
        [ValueError("Invalid JSON"), {"parsed": parsed, "parsing_error": None}]
    )
    delays = []
    monkeypatch.setattr(tools_module.time, "sleep", delays.append)

    result = tools_module.invoke_structured_output(
        structured_llm,
        ["prompt"],
        operation="test measurement",
        max_attempts=3,
        retry_initial_seconds=0.25,
    )

    assert result is parsed
    assert structured_llm.calls == 2
    assert delays == [0.25]


def test_structured_output_recovers_valid_json_from_a_markdown_fence():
    answers = {field_name: 1 for field_name in BFI44.model_fields}
    structured_llm = _FlakyStructuredLLM(
        [
            {
                "parsed": None,
                "raw": _RawMessage(
                    "```json\n" + json.dumps(answers, indent=2) + "\n```"
                ),
                "parsing_error": ValueError("Invalid JSON"),
            }
        ]
    )

    result = tools_module.invoke_structured_output(
        structured_llm,
        ["prompt"],
        operation="test measurement",
        schema=BFI44,
        max_attempts=3,
    )

    assert isinstance(result, BFI44)
    assert result.q1.value == 1
    assert structured_llm.calls == 1


def test_structured_output_recovery_rejects_incomplete_json():
    result = tools_module._recover_structured_response(
        {
            "raw": _RawMessage("Model explanation:\n```json\n{\"q1\": 1}\n```")
        },
        BFI44,
    )

    assert result is None


def test_structured_output_raises_only_after_the_attempt_limit(monkeypatch):
    structured_llm = _FlakyStructuredLLM(
        [
            {"parsed": None, "parsing_error": ValueError("Invalid JSON")},
            {"parsed": None, "parsing_error": ValueError("Invalid JSON")},
            {"parsed": None, "parsing_error": ValueError("Invalid JSON")},
        ]
    )
    monkeypatch.setattr(tools_module.time, "sleep", lambda _: None)

    with pytest.raises(RuntimeError, match="failed after 3 structured-output attempts"):
        tools_module.invoke_structured_output(
            structured_llm,
            ["prompt"],
            operation="test measurement",
            max_attempts=3,
        )

    assert structured_llm.calls == 3


def test_structured_output_does_not_retry_a_deterministic_request_error(monkeypatch):
    class NotFoundError(Exception):
        status_code = 404

    structured_llm = _FlakyStructuredLLM(
        [NotFoundError("No endpoints found"), {"parsed": object()}]
    )
    monkeypatch.setattr(tools_module.time, "sleep", lambda _: pytest.fail("must not retry"))

    with pytest.raises(RuntimeError, match="failed after 1 structured-output attempt"):
        tools_module.invoke_structured_output(
            structured_llm,
            ["prompt"],
            operation="test measurement",
            max_attempts=3,
        )

    assert structured_llm.calls == 1


def test_structured_output_method_is_forwarded_only_when_selected():
    llm = _RecordingLLM()

    runnable = tools_module.create_structured_output_runnable(
        llm,
        object,
        method="function_calling",
    )

    assert runnable is not None
    assert llm.calls == [
        (
            object,
            {
                "include_raw": True,
                "method": "function_calling",
                "parallel_tool_calls": None,
            },
        )
    ]

    tools_module.create_structured_output_runnable(llm, object)

    assert llm.calls[-1] == (object, {"include_raw": True})


def test_claude_omits_an_unsupported_reasoning_parameter(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "claude")
    monkeypatch.setenv("OPENROUTER_REASONING_EFFORT", "none")

    cfg = config_module.Config.from_env()

    assert cfg.openrouter_reasoning_enabled is None


def test_openrouter_requires_all_request_parameters(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_REASONING_EFFORT", "none")
    cfg = config_module.Config.from_env()

    captured_kwargs = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

    fake_module = ModuleType("langchain_openai")
    fake_module.ChatOpenAI = FakeChatOpenAI
    monkeypatch.setitem(sys.modules, "langchain_openai", fake_module)

    result = llm_module.create_openrouter_llm(cfg)

    assert isinstance(result, FakeChatOpenAI)
    assert captured_kwargs["extra_body"] == {
        "provider": {"require_parameters": True},
        "reasoning": {"enabled": False},
    }


def test_openrouter_uses_reasoning_effort_when_requested(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_REASONING_EFFORT", "high")
    cfg = config_module.Config.from_env()

    captured_kwargs = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

    fake_module = ModuleType("langchain_openai")
    fake_module.ChatOpenAI = FakeChatOpenAI
    monkeypatch.setitem(sys.modules, "langchain_openai", fake_module)

    llm_module.create_openrouter_llm(cfg)

    assert captured_kwargs["extra_body"]["reasoning"] == {"effort": "high"}


def test_structured_output_retry_settings_come_from_environment(monkeypatch):
    monkeypatch.setenv("STRUCTURED_OUTPUT_MAX_ATTEMPTS", "5")
    monkeypatch.setenv("STRUCTURED_OUTPUT_RETRY_INITIAL_SECONDS", "1.25")

    cfg = config_module.Config.from_env()

    assert cfg.structured_output_max_attempts == 5
    assert cfg.structured_output_retry_initial_seconds == 1.25
