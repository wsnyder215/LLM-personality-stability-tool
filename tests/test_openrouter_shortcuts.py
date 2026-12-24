from types import SimpleNamespace

import pytest

from ai_in_loop import config as config_module
from ai_in_loop import llm as llm_module


@pytest.mark.parametrize(
    ("provider", "expected_model"),
    [
        ("claude", config_module.OPENROUTER_CLAUDE_3_HAIKU),
        ("deepseek", config_module.OPENROUTER_DEEPSEEK_V4_FLASH),
    ],
)
def test_openrouter_shortcuts_select_the_requested_models(
    monkeypatch,
    provider,
    expected_model,
):
    """Provider aliases take precedence over OPENROUTER_MODEL."""
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv("OPENROUTER_MODEL", "example/custom-model")

    cfg = config_module.Config.from_env()

    assert cfg.llm_provider == provider
    assert cfg.openrouter_model == expected_model


@pytest.mark.parametrize(
    ("provider", "expected_method"),
    [
        ("claude", config_module.OPENROUTER_STRUCTURED_OUTPUT_FUNCTION_CALLING),
        ("deepseek", config_module.OPENROUTER_STRUCTURED_OUTPUT_JSON_SCHEMA),
    ],
)
def test_openrouter_shortcuts_select_a_compatible_structured_output_method(
    monkeypatch,
    provider,
    expected_method,
):
    monkeypatch.setenv("LLM_PROVIDER", provider)

    cfg = config_module.Config.from_env()

    assert cfg.openrouter_structured_output_method == expected_method


@pytest.mark.parametrize("provider", ["claude", "deepseek"])
def test_openrouter_shortcuts_use_the_openrouter_factory(monkeypatch, provider):
    expected = object()
    called_with = []

    def create_openrouter_llm(cfg):
        called_with.append(cfg)
        return expected

    monkeypatch.setattr(llm_module, "create_openrouter_llm", create_openrouter_llm)

    result = llm_module.get_llm(SimpleNamespace(llm_provider=provider))

    assert result is expected
    assert called_with[0].llm_provider == provider


def test_openrouter_provider_uses_an_explicit_model(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_MODEL", "example/custom-model")

    cfg = config_module.Config.from_env()

    assert cfg.openrouter_model == "example/custom-model"
