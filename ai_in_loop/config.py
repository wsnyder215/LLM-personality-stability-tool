"""Configuration for the experimental runs.

This module defines runtime configuration loaded from environment variables.
"""

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import AbstractSet, Mapping
from types import MappingProxyType

from dotenv import dotenv_values


OPENROUTER_QWEN3_235B_A22B_INSTRUCT_2507 = "qwen/qwen3-235b-a22b-2507"
OPENROUTER_LLAMA_3_3_70B_INSTRUCT = "meta-llama/llama-3.3-70b-instruct"
OPENROUTER_CLAUDE_3_HAIKU = "anthropic/claude-3-haiku"
OPENROUTER_DEEPSEEK_V4_FLASH = "deepseek/deepseek-v4-flash"
OPENROUTER_STRUCTURED_OUTPUT_JSON_SCHEMA = "json_schema"
OPENROUTER_STRUCTURED_OUTPUT_FUNCTION_CALLING = "function_calling"

_OPENROUTER_MODEL_BY_PROVIDER_ALIAS = MappingProxyType({
    "qwen": OPENROUTER_QWEN3_235B_A22B_INSTRUCT_2507,
    "llama": OPENROUTER_LLAMA_3_3_70B_INSTRUCT,
    "claude": OPENROUTER_CLAUDE_3_HAIKU,
    "deepseek": OPENROUTER_DEEPSEEK_V4_FLASH,
})
_OPENROUTER_STRUCTURED_OUTPUT_METHOD_BY_MODEL = MappingProxyType({
    # Claude 3 Haiku supports OpenRouter tool calling but not JSON-schema
    # structured output. Function calling still produces the same Pydantic
    # measurement object without changing the experimental prompt or scoring.
    OPENROUTER_CLAUDE_3_HAIKU: OPENROUTER_STRUCTURED_OUTPUT_FUNCTION_CALLING,
})
_VALID_PROVIDERS = frozenset({
    "gemini",
    "gpt",  # Backward-compatible alias for OpenAI direct.
    "openai",
    "openrouter",
    "qwen",  # Convenience OpenRouter model alias.
    "llama",  # Convenience OpenRouter model alias.
    "claude",  # Convenience OpenRouter model alias for Claude 3 Haiku.
    "deepseek",  # Convenience OpenRouter model alias for DeepSeek v4 Flash.
    "anthropic",  # Direct Anthropic API (legacy explicit provider).
    "mock",
})
_VALID_REASONING_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh"})


def canonical_provider(provider: str) -> str:
    if provider in _OPENROUTER_MODEL_BY_PROVIDER_ALIAS:
        return "openrouter"
    return "openai" if provider == "gpt" else provider


@dataclass(frozen=True)
class Config:
    """Runtime configuration loaded from environment variables."""

    # LLM provider selection
    llm_provider: str

    # Gemini configuration
    gemini_api_key: str | None = field(repr=False)
    gemini_model: str
    gemini_temperature: float
    gemini_thinking_level: str | None  # For Gemini 3+: None, "low", "medium", "high"
    gemini_thinking_budget: int | None  # For Gemini 2.5: None or 0 = disabled, positive int = token budget
    gemini_batch_enabled: bool
    gemini_batch_window_seconds: float
    gemini_batch_poll_interval_seconds: float
    gemini_batch_timeout_seconds: float

    # OpenAI direct configuration. The "gpt" provider remains supported.
    gpt_api_key: str | None = field(repr=False)
    gpt_model: str
    gpt_temperature: float | None
    gpt_reasoning_effort: str | None
    gpt_prompt_cache_key: str | None
    gpt_prompt_cache_retention: str | None
    gpt_batch_enabled: bool
    gpt_batch_window_seconds: float
    gpt_batch_poll_interval_seconds: float
    gpt_batch_timeout_seconds: float

    # OpenRouter configuration
    openrouter_api_key: str | None = field(repr=False)
    openrouter_model: str
    openrouter_temperature: float | None
    openrouter_reasoning_effort: str | None
    openrouter_reasoning_enabled: bool | None
    openrouter_structured_output_method: str
    openrouter_site_url: str | None
    openrouter_app_name: str | None
    openrouter_session_id: str | None

    # Structured-output reliability settings
    structured_output_max_attempts: int
    structured_output_retry_initial_seconds: float

    # Direct Anthropic configuration
    claude_api_key: str | None = field(repr=False)
    claude_model: str
    claude_temperature: float | None

    # Retained for callers constructing legacy snapshots. Unused by adapters.
    api_email: str = ""

    @property
    def effective_provider(self) -> str:
        return canonical_provider(self.llm_provider)

    @property
    def effective_model(self) -> str:
        return {
            "gemini": self.gemini_model,
            "openai": self.gpt_model,
            "openrouter": self.openrouter_model,
            "anthropic": self.claude_model,
            "mock": "mock",
        }[self.effective_provider]

    @staticmethod
    def mock() -> "Config":
        """Select the deterministic mock without reading the environment or .env."""
        return Config._from_settings({})

    @staticmethod
    def from_env(*, provider: str | None = None, model: str | None = None) -> "Config":
        """Read .env in the working directory, then overlay the process environment.

        Optional provider and model keywords override that snapshot for this run.
        Use a canonical provider name to select a model. OpenRouter shortcuts
        already identify a specific model.

        Environment variables:
            LLM_PROVIDER: Which LLM to use ("gemini", "gpt"/"openai",
                "openrouter", "qwen", "llama", "claude", "deepseek",
                "anthropic", or "mock", default: "mock"). The "claude"
                and "deepseek" shortcuts use OpenRouter; use "anthropic" for
                the direct Anthropic API.

            Gemini settings:
                GEMINI_API_KEY: API key for Gemini
                GEMINI_MODEL: Model name (default: "gemini-2.5-flash")
                GEMINI_TEMPERATURE: Temperature (default: 0.7)
                GEMINI_THINKING_LEVEL: For Gemini 3+ models (default: "none")
                GEMINI_THINKING_BUDGET: For Gemini 2.5 models (default: 0)
                GEMINI_BATCH_ENABLED: Route concurrent calls through Batch API (default: false)
                GEMINI_BATCH_WINDOW_SECONDS: Time to collect concurrent calls (default: 0.25)
                GEMINI_BATCH_POLL_INTERVAL_SECONDS: Job polling interval (default: 30)
                GEMINI_BATCH_TIMEOUT_SECONDS: Maximum wait per batch job (default: 86400)

            OpenAI direct settings:
                OPENAI_API_KEY or GPT_API_KEY: API key for OpenAI
                OPENAI_MODEL or GPT_MODEL: Model name (default: "gpt-5-mini")
                OPENAI_TEMPERATURE or GPT_TEMPERATURE: Temperature. Leave empty
                    for GPT-5/o-series reasoning models.
                OPENAI_REASONING_EFFORT or GPT_REASONING_EFFORT: Optional
                    reasoning effort (none/minimal/low/medium/high/xhigh)
                OPENAI_PROMPT_CACHE_KEY or GPT_PROMPT_CACHE_KEY: Optional stable
                    cache key for requests with shared prompt prefixes
                OPENAI_PROMPT_CACHE_RETENTION or GPT_PROMPT_CACHE_RETENTION:
                    Optional cache retention policy (in_memory or 24h)
                GPT_BATCH_ENABLED: Route concurrent OpenAI calls through the
                    asynchronous OpenAI Batch API (default: false)
                GPT_BATCH_WINDOW_SECONDS: Time to collect concurrent calls (default: 0.25)
                GPT_BATCH_POLL_INTERVAL_SECONDS: Job polling interval (default: 30)
                GPT_BATCH_TIMEOUT_SECONDS: Maximum wait per batch job (default: 86400)

            OpenRouter settings:
                OPENROUTER_API_KEY: API key for OpenRouter
                OPENROUTER_MODEL: Model slug (default: Qwen3 235B A22B Instruct 2507)
                OPENROUTER_TEMPERATURE: Temperature (default: 0.7)
                OPENROUTER_REASONING_EFFORT: Optional reasoning effort for models
                    that support OpenRouter's reasoning parameter. Set to none
                    to explicitly disable reasoning; leave blank to use the
                    model's default behavior.
                Structured output is selected automatically: Claude 3 Haiku
                    uses function calling, while other OpenRouter models use
                    JSON-schema structured output.
                OPENROUTER_SITE_URL: Optional HTTP-Referer attribution header
                OPENROUTER_APP_NAME: Optional X-OpenRouter-Title attribution header
                OPENROUTER_SESSION_ID: Optional sticky-routing/cache session header

            Structured-output reliability settings:
                STRUCTURED_OUTPUT_MAX_ATTEMPTS: Total attempts for a malformed
                    or failed structured-output request (default: 3)
                STRUCTURED_OUTPUT_RETRY_INITIAL_SECONDS: Delay before the first
                    structured-output retry; subsequent retries use exponential
                    backoff (default: 0.5)

            Claude settings:
                CLAUDE_API_KEY: API key for Anthropic
                CLAUDE_MODEL: Model name (default: "claude-3-5-sonnet-20241022")
                CLAUDE_TEMPERATURE: Temperature (default: 0.7). Set none to omit.

        """
        file_settings = dotenv_values(Path.cwd() / ".env")
        env = {key: value for key, value in file_settings.items() if value is not None}
        env.update(os.environ)

        if provider is not None:
            env["LLM_PROVIDER"] = provider
        if model is not None:
            selected = env.get("LLM_PROVIDER", "mock").strip().lower()
            model_key = {"gemini": "GEMINI_MODEL", "openai": "OPENAI_MODEL",
                         "gpt": "OPENAI_MODEL", "openrouter": "OPENROUTER_MODEL",
                         "anthropic": "CLAUDE_MODEL"}.get(selected)
            if model_key is None or not model.strip():
                raise ValueError("Specify a nonempty model and a direct provider or 'openrouter'.")
            env[model_key] = model.strip()
        return Config._from_settings(env)

    @staticmethod
    def _from_settings(env: Mapping[str, str]) -> "Config":
        llm_provider = env.get("LLM_PROVIDER", "mock").strip().lower()
        if llm_provider not in _VALID_PROVIDERS:
            raise ValueError(
                f"Unknown LLM_PROVIDER {llm_provider!r}. "
                f"Choose one of {', '.join(sorted(_VALID_PROVIDERS))}."
            )

        # Gemini configuration
        gemini_api_key = _clean_env(env.get("GEMINI_API_KEY"))
        gemini_model = env.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
        gemini_temp_str = env.get("GEMINI_TEMPERATURE", "0.7").strip()
        gemini_thinking_level_str = env.get("GEMINI_THINKING_LEVEL", "none").strip().lower()

        gemini_temperature = _finite_float(gemini_temp_str, "GEMINI_TEMPERATURE")
        if not gemini_model:
            raise ValueError("GEMINI_MODEL must contain a model name.")
        if gemini_thinking_level_str not in {"none", "low", "medium", "high"}:
            raise ValueError("GEMINI_THINKING_LEVEL must be none, low, medium or high.")
        gemini_thinking_level = (
            None if gemini_thinking_level_str == "none" else gemini_thinking_level_str
        )
        try:
            gemini_thinking_budget = int(env.get("GEMINI_THINKING_BUDGET", "").strip() or "0")
        except ValueError as error:
            raise ValueError("GEMINI_THINKING_BUDGET must be an integer.") from error
        if gemini_thinking_budget < -1:
            raise ValueError("GEMINI_THINKING_BUDGET must be -1 or greater.")

        gemini_batch_enabled = _parse_bool(
            env.get("GEMINI_BATCH_ENABLED", "false"),
            "GEMINI_BATCH_ENABLED",
        )
        gemini_batch_window_seconds = _parse_nonnegative_float(
            env.get("GEMINI_BATCH_WINDOW_SECONDS", "0.25"),
            "GEMINI_BATCH_WINDOW_SECONDS",
        )
        gemini_batch_poll_interval_seconds = _parse_positive_float(
            env.get("GEMINI_BATCH_POLL_INTERVAL_SECONDS", "30"),
            "GEMINI_BATCH_POLL_INTERVAL_SECONDS",
        )
        gemini_batch_timeout_seconds = _parse_positive_float(
            env.get("GEMINI_BATCH_TIMEOUT_SECONDS", "86400"),
            "GEMINI_BATCH_TIMEOUT_SECONDS",
        )

        # OpenAI direct configuration
        gpt_api_key = _env_first(env, "OPENAI_API_KEY", "GPT_API_KEY")
        gpt_model = _env_first(env, "OPENAI_MODEL", "GPT_MODEL") or "gpt-5-mini"
        gpt_temperature_default = None if _model_omits_temperature(gpt_model) else 0.7
        gpt_temperature = _parse_optional_float(
            _env_first(env, "OPENAI_TEMPERATURE", "GPT_TEMPERATURE"),
            "OPENAI_TEMPERATURE/GPT_TEMPERATURE",
            gpt_temperature_default,
        )
        gpt_reasoning_effort = _parse_optional_choice(
            _env_first(env, "OPENAI_REASONING_EFFORT", "GPT_REASONING_EFFORT"),
            "OPENAI_REASONING_EFFORT/GPT_REASONING_EFFORT",
            "minimal" if _model_supports_reasoning_effort(gpt_model) else None,
            _VALID_REASONING_EFFORTS,
        )
        gpt_prompt_cache_key = (
            _env_first(env, "OPENAI_PROMPT_CACHE_KEY", "GPT_PROMPT_CACHE_KEY")
            or "llm-personality-stability"
        )
        gpt_prompt_cache_retention = _parse_optional_choice(
            _env_first(env, "OPENAI_PROMPT_CACHE_RETENTION", "GPT_PROMPT_CACHE_RETENTION"),
            "OPENAI_PROMPT_CACHE_RETENTION/GPT_PROMPT_CACHE_RETENTION",
            None,
            {"in_memory", "24h"},
        )
        gpt_batch_enabled = _parse_bool(
            env.get("GPT_BATCH_ENABLED", "false"),
            "GPT_BATCH_ENABLED",
        )
        gpt_batch_window_seconds = _parse_nonnegative_float(
            env.get("GPT_BATCH_WINDOW_SECONDS", "0.25"),
            "GPT_BATCH_WINDOW_SECONDS",
        )
        gpt_batch_poll_interval_seconds = _parse_positive_float(
            env.get("GPT_BATCH_POLL_INTERVAL_SECONDS", "30"),
            "GPT_BATCH_POLL_INTERVAL_SECONDS",
        )
        gpt_batch_timeout_seconds = _parse_positive_float(
            env.get("GPT_BATCH_TIMEOUT_SECONDS", "86400"),
            "GPT_BATCH_TIMEOUT_SECONDS",
        )

        # OpenRouter configuration
        openrouter_api_key = _clean_env(env.get("OPENROUTER_API_KEY"))
        openrouter_model = (
            _OPENROUTER_MODEL_BY_PROVIDER_ALIAS.get(llm_provider)
            or _env_first(env, "OPENROUTER_MODEL")
            or OPENROUTER_QWEN3_235B_A22B_INSTRUCT_2507
        )
        openrouter_temperature = _parse_optional_float(
            env.get("OPENROUTER_TEMPERATURE"),
            "OPENROUTER_TEMPERATURE",
            0.7,
        )
        openrouter_reasoning_value = _clean_env(
            env.get("OPENROUTER_REASONING_EFFORT")
        )
        openrouter_reasoning_effort = _parse_optional_choice(
            openrouter_reasoning_value,
            "OPENROUTER_REASONING_EFFORT",
            None,
            _VALID_REASONING_EFFORTS,
        )
        openrouter_reasoning_enabled = (
            False
            if openrouter_reasoning_value
            and openrouter_reasoning_value.lower() in {"none", "null", "off", "false"}
            # Claude 3 Haiku has no reasoning parameter on OpenRouter. Omitting
            # it is equivalent to disabling it and keeps require_parameters
            # from excluding the model's only endpoint.
            and openrouter_model.split(":", 1)[0] != OPENROUTER_CLAUDE_3_HAIKU
            else None
        )
        openrouter_structured_output_method = (
            _OPENROUTER_STRUCTURED_OUTPUT_METHOD_BY_MODEL.get(
                openrouter_model.split(":", 1)[0],
                OPENROUTER_STRUCTURED_OUTPUT_JSON_SCHEMA,
            )
        )
        openrouter_site_url = _clean_env(env.get("OPENROUTER_SITE_URL"))
        openrouter_app_name = _clean_env(env.get("OPENROUTER_APP_NAME"))
        openrouter_session_id = _clean_env(env.get("OPENROUTER_SESSION_ID"))

        # Structured-output reliability configuration
        structured_output_max_attempts = _parse_positive_int(
            env.get("STRUCTURED_OUTPUT_MAX_ATTEMPTS", "3"),
            "STRUCTURED_OUTPUT_MAX_ATTEMPTS",
        )
        structured_output_retry_initial_seconds = _parse_nonnegative_float(
            env.get("STRUCTURED_OUTPUT_RETRY_INITIAL_SECONDS", "0.5"),
            "STRUCTURED_OUTPUT_RETRY_INITIAL_SECONDS",
        )

        # Claude configuration
        claude_api_key = _clean_env(env.get("CLAUDE_API_KEY"))
        claude_model = env.get("CLAUDE_MODEL", "claude-3-5-sonnet-20241022").strip()
        claude_temp_str = env.get("CLAUDE_TEMPERATURE", "0.7").strip()

        claude_temperature = _parse_optional_float(claude_temp_str, "CLAUDE_TEMPERATURE", None)
        if not claude_model:
            raise ValueError("CLAUDE_MODEL must contain a model name.")

        return Config(
            llm_provider=llm_provider,
            gemini_api_key=gemini_api_key,
            gemini_model=gemini_model,
            gemini_temperature=gemini_temperature,
            gemini_thinking_level=gemini_thinking_level,
            gemini_thinking_budget=gemini_thinking_budget,
            gemini_batch_enabled=gemini_batch_enabled,
            gemini_batch_window_seconds=gemini_batch_window_seconds,
            gemini_batch_poll_interval_seconds=gemini_batch_poll_interval_seconds,
            gemini_batch_timeout_seconds=gemini_batch_timeout_seconds,
            gpt_api_key=gpt_api_key,
            gpt_model=gpt_model,
            gpt_temperature=gpt_temperature,
            gpt_reasoning_effort=gpt_reasoning_effort,
            gpt_prompt_cache_key=gpt_prompt_cache_key,
            gpt_prompt_cache_retention=gpt_prompt_cache_retention,
            gpt_batch_enabled=gpt_batch_enabled,
            gpt_batch_window_seconds=gpt_batch_window_seconds,
            gpt_batch_poll_interval_seconds=gpt_batch_poll_interval_seconds,
            gpt_batch_timeout_seconds=gpt_batch_timeout_seconds,
            openrouter_api_key=openrouter_api_key,
            openrouter_model=openrouter_model,
            openrouter_temperature=openrouter_temperature,
            openrouter_reasoning_effort=openrouter_reasoning_effort,
            openrouter_reasoning_enabled=openrouter_reasoning_enabled,
            openrouter_structured_output_method=openrouter_structured_output_method,
            openrouter_site_url=openrouter_site_url,
            openrouter_app_name=openrouter_app_name,
            openrouter_session_id=openrouter_session_id,
            structured_output_max_attempts=structured_output_max_attempts,
            structured_output_retry_initial_seconds=structured_output_retry_initial_seconds,
            claude_api_key=claude_api_key,
            claude_model=claude_model,
            claude_temperature=claude_temperature,
            api_email=env.get("API_EMAIL", "").strip(),
        )


def _clean_env(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _env_first(env: Mapping[str, str], *names: str) -> str | None:
    for name in names:
        value = _clean_env(env.get(name))
        if value is not None:
            return value
    return None


def _model_omits_temperature(model: str) -> bool:
    model_id = model.split("/")[-1].lower()
    return model_id.startswith(("gpt-5", "o1", "o3", "o4"))


def _model_supports_reasoning_effort(model: str) -> bool:
    model_id = model.split("/")[-1].lower()
    return model_id.startswith(("gpt-5", "o1", "o3", "o4"))


def _parse_optional_float(
    value: str | None,
    variable_name: str,
    default: float | None,
) -> float | None:
    cleaned = _clean_env(value)
    if cleaned is None or cleaned.lower() in {"none", "null"}:
        return default
    return _finite_float(cleaned, variable_name)


def _finite_float(value: str, variable_name: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise ValueError(f"{variable_name} must be a finite number.") from error
    if not math.isfinite(parsed):
        raise ValueError(f"{variable_name} must be a finite number.")
    return parsed


def _parse_optional_choice(
    value: str | None,
    variable_name: str,
    default: str | None,
    choices: AbstractSet[str],
) -> str | None:
    cleaned = _clean_env(value)
    if cleaned is None:
        return default
    normalized = cleaned.lower()
    if normalized in {"none", "null", "off", "false"}:
        return None
    if normalized in choices:
        return normalized
    joined = "/".join(sorted(choices))
    raise ValueError(f"{variable_name} must be one of {joined}, got {value!r}.")


def _parse_bool(value: str, variable_name: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError(f"{variable_name} must be a boolean, got {value!r}.")


def _parse_nonnegative_float(value: str, variable_name: str) -> float:
    parsed = _finite_float(value, variable_name)
    if parsed < 0:
        raise ValueError(f"{variable_name} must be a non-negative number.")
    return parsed


def _parse_positive_int(value: str, variable_name: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise ValueError(f"{variable_name} must be a positive integer.") from error
    if parsed < 1:
        raise ValueError(f"{variable_name} must be a positive integer.")
    return parsed


def _parse_positive_float(value: str, variable_name: str) -> float:
    parsed = _finite_float(value, variable_name)
    if parsed <= 0:
        raise ValueError(f"{variable_name} must be a positive number.")
    return parsed
