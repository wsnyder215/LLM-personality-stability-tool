"""Provider configuration must fail before a request can change experiment results."""

import sys
from dataclasses import replace

import pytest

from ai_in_loop.config import Config
from ai_in_loop.llm import MockChatModel, get_llm


@pytest.mark.parametrize(("provider", "credential"), [
    ("gemini", "GEMINI_API_KEY"),
    ("gpt", "OPENAI_API_KEY"),
    ("openai", "GPT_API_KEY"),
    ("openrouter", "OPENROUTER_API_KEY"),
    ("qwen", "OPENROUTER_API_KEY"),
    ("llama", "OPENROUTER_API_KEY"),
    ("claude", "OPENROUTER_API_KEY"),
    ("deepseek", "OPENROUTER_API_KEY"),
    ("anthropic", "CLAUDE_API_KEY"),
])
def test_real_provider_requires_credential(monkeypatch, provider, credential):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    with pytest.raises(ValueError, match=credential):
        get_llm(Config.from_env())


@pytest.mark.parametrize(("provider", "key", "module"), [
    ("gemini", "GEMINI_API_KEY", "langchain_google_genai"),
    ("openai", "OPENAI_API_KEY", "langchain_openai"),
    ("openrouter", "OPENROUTER_API_KEY", "langchain_openai"),
    ("anthropic", "CLAUDE_API_KEY", "langchain_anthropic"),
])
def test_real_provider_requires_adapter(monkeypatch, provider, key, module):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv(key, "offline-test-key")
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(ImportError, match=module.replace("_", "-")):
        get_llm(Config.from_env())


def test_unknown_provider_is_rejected(monkeypatch):
    cfg = Config.from_env()
    with pytest.raises(ValueError, match="typo"):
        get_llm(replace(cfg, llm_provider="typo"))
    monkeypatch.setenv("LLM_PROVIDER", "typo")
    with pytest.raises(ValueError, match="typo"):
        Config.from_env()


def test_mock_is_default_and_shell_selection_overrides_dotenv(monkeypatch, tmp_path):
    monkeypatch.delenv("LLM_PROVIDER")
    assert isinstance(get_llm(Config.from_env()), MockChatModel)
    (tmp_path / ".env").write_text("LLM_PROVIDER=openai\n", encoding="utf-8")
    assert Config.from_env().llm_provider == "openai"
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    assert isinstance(get_llm(Config.from_env()), MockChatModel)
    (tmp_path / ".env").write_text("LLM_PROVIDER=mock\n", encoding="utf-8")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        get_llm(Config.from_env())


@pytest.mark.parametrize(("variable", "bad_value"), [
    ("GEMINI_MODEL", " "),
    ("GEMINI_TEMPERATURE", "warm"),
    ("CLAUDE_TEMPERATURE", "NaN"),
    ("OPENROUTER_REASONING_EFFORT", "lots"),
    ("GEMINI_BATCH_ENABLED", "sometimes"),
    ("GPT_BATCH_WINDOW_SECONDS", "-1"),
    ("GPT_BATCH_TIMEOUT_SECONDS", "inf"),
    ("STRUCTURED_OUTPUT_MAX_ATTEMPTS", "0"),
])
def test_invalid_setting_names_the_variable(monkeypatch, variable, bad_value):
    monkeypatch.setenv(variable, bad_value)
    with pytest.raises(ValueError, match=variable):
        Config.from_env()


def test_direct_anthropic_can_omit_temperature(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    factory = Mock()
    monkeypatch.setitem(sys.modules, "langchain_anthropic", SimpleNamespace(ChatAnthropic=factory))
    monkeypatch.setenv("CLAUDE_API_KEY", "test-key")
    monkeypatch.setenv("CLAUDE_TEMPERATURE", "none")
    cfg = Config.from_env(provider="anthropic", model="selected-model")
    get_llm(cfg)
    factory.assert_called_once_with(model="selected-model", api_key="test-key")
