"""LLM setup for an individual model instance.

This module provides:
- MockChatModel: Deterministic mock for testing without API calls
- Model factory functions for each provider (create_gemini_llm, create_gpt_llm, etc.)
- get_llm: Factory function to get the appropriate LLM based on config
- get_text: Helper to extract text from LLM responses
"""

from dataclasses import dataclass
import json
import os
import tempfile
import threading
import time
from uuid import uuid4
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field, PrivateAttr

from .config import Config, canonical_provider


class MockChatModel(BaseChatModel):
    """Deterministic mock chat model for testing without API calls.

    Returns predictable responses based on the input prompt, useful for
    stable tests and offline development.
    """

    @property
    def _llm_type(self) -> str:
        return "mock"

    def bind_tools(self, tools: list, **kwargs: Any) -> "MockChatModel":
        """Return self (mock doesn't use tools)."""
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Generate a response based on the input messages."""
        # Find the last human message content
        human_content = ""
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                human_content = str(msg.content)
                break
        # Default mock response
        line_count = human_content.count("\n") + 1
        char_count = len(human_content)
        mock_text = f"[MOCK] Received {line_count} line(s), {char_count} char(s)"

        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=mock_text))]
        )

    def with_structured_output(self, schema: Any, include_raw: bool = False, **kwargs: Any) -> Any:
        class MockStructuredLLM:
            def __init__(self, schema_cls, include_raw_flag):
                self.schema_cls = schema_cls
                self.include_raw = include_raw_flag

            def invoke(self, *args, **kwargs):
                mock_data = {}
                if hasattr(self.schema_cls, "model_fields"):
                    for field_name, field in self.schema_cls.model_fields.items():
                        if hasattr(field.annotation, "__name__"):
                            type_name = field.annotation.__name__
                            if type_name in ["Likert", "Score"]:
                                mock_data[field_name] = 3
                            else:
                                mock_data[field_name] = 1
                        else:
                            mock_data[field_name] = 1

                parsed_obj = self.schema_cls(**mock_data)

                if self.include_raw:
                    from langchain_core.messages import AIMessage
                    return {
                        "parsed": parsed_obj,
                        "raw": AIMessage(content="Mock structured output"),
                        "parsing_error": None
                    }
                return parsed_obj

        return MockStructuredLLM(schema, include_raw)


@dataclass
class _PendingGeminiRequest:
    messages: list[BaseMessage]
    schema: Any | None
    event: threading.Event
    response: AIMessage | None = None
    error: BaseException | None = None


class GeminiBatchError(RuntimeError):
    """Terminal for this invocation. Outer measurement retries must not replay it."""


class GeminiBatchChatModel(BaseChatModel):
    """LangChain-compatible Gemini model backed by asynchronous batch jobs.

    Calls arriving from different experiment worker threads within the configured
    collection window are submitted as one inline Gemini Batch API job.
    """

    model: str
    api_key: str = Field(repr=False, exclude=True)
    temperature: float = 0.7
    thinking_level: str | None = None
    thinking_budget: int | None = None
    batch_window_seconds: float = 0.25
    poll_interval_seconds: float = 30.0
    timeout_seconds: float = 86400.0

    _client: Any = PrivateAttr()
    _pending: list[_PendingGeminiRequest] = PrivateAttr(default_factory=list)
    _pending_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    _timer_active: bool = PrivateAttr(default=False)

    def __init__(self, **data: Any) -> None:
        super().__init__(**data)
        try:
            from google import genai
        except ImportError as exc:
            raise ImportError(
                "google-genai is required when GEMINI_BATCH_ENABLED=true"
            ) from exc
        # A lost acknowledgement can hide an accepted, billable job. Disable
        # transport retries as well as application-level creation retries.
        self._client = genai.Client(
            api_key=self.api_key, http_options={"retry_options": {"attempts": 1}}
        )

    @property
    def _llm_type(self) -> str:
        return "gemini-batch"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if stop:
            raise ValueError("Gemini batch mode does not currently support stop sequences")
        message = self._submit(messages, schema=None)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def with_structured_output(
        self,
        schema: Any,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Any:
        if kwargs:
            unsupported = ", ".join(sorted(kwargs))
            raise ValueError(
                f"Unsupported structured-output options in Gemini batch mode: {unsupported}"
            )
        parent = self

        class GeminiBatchStructuredOutput:
            def invoke(self, messages: Any, **invoke_kwargs: Any) -> Any:
                if invoke_kwargs:
                    unsupported = ", ".join(sorted(invoke_kwargs))
                    raise ValueError(
                        f"Unsupported invoke options in Gemini batch mode: {unsupported}"
                    )
                normalized = parent._convert_input(messages).to_messages()
                raw = parent._submit(normalized, schema=schema)
                parsing_error = None
                parsed = None
                try:
                    parsed = schema.model_validate_json(parent._message_text(raw))
                except Exception as exc:
                    parsing_error = exc
                    if not include_raw:
                        raise
                if include_raw:
                    return {
                        "parsed": parsed,
                        "raw": raw,
                        "parsing_error": parsing_error,
                    }
                return parsed

        return GeminiBatchStructuredOutput()

    def _submit(
        self,
        messages: list[BaseMessage],
        schema: Any | None,
    ) -> AIMessage:
        pending = _PendingGeminiRequest(
            messages=list(messages),
            schema=schema,
            event=threading.Event(),
        )
        with self._pending_lock:
            self._pending.append(pending)
            if not self._timer_active:
                self._timer_active = True
                threading.Thread(target=self._flush_after_window, daemon=True).start()

        pending.event.wait()
        if pending.error is not None:
            raise pending.error
        if pending.response is None:
            raise RuntimeError("Gemini batch request completed without a response")
        return pending.response

    def _flush_after_window(self) -> None:
        time.sleep(self.batch_window_seconds)
        with self._pending_lock:
            requests = self._pending
            self._pending = []
            self._timer_active = False

        try:
            self._run_batch(requests)
        except BaseException as exc:
            error = exc
            if not isinstance(exc, GeminiBatchError):
                error = GeminiBatchError(f"Could not complete Gemini batch: {exc}")
                error.__cause__ = exc
            for request in requests:
                if request.response is None and request.error is None:
                    request.error = error
        finally:
            for request in requests:
                request.event.set()

    def _run_batch(self, requests: list[_PendingGeminiRequest]) -> None:
        deadline = time.monotonic() + self.timeout_seconds
        for attempt in range(3):
            if not requests:
                return
            job = self._submit_and_poll(requests, deadline)
            requests = self._collect_results(job, requests, can_retry=attempt < 2)
            if requests:
                delay = 2 ** attempt
                if time.monotonic() + delay >= deadline:
                    raise GeminiBatchError(f"Retry deadline reached after {job.name}")
                time.sleep(delay)

    def _submit_and_poll(self, requests, deadline):
        inline_requests = []
        for index, request in enumerate(requests):
            item = self._build_inline_request(request.messages, request.schema)
            item["metadata"] = {"key": str(index)}
            inline_requests.append(item)

        label = f"personality-experiment-{uuid4().hex}"
        if time.monotonic() >= deadline:
            raise GeminiBatchError("Batch deadline reached before submission")
        try:
            job = self._client.batches.create(
                model=self.model, src=inline_requests, config={"display_name": label}
            )
        except Exception as exc:
            raise GeminiBatchError(
                f"Creation of Gemini batch {label} was not confirmed. "
                "Check the provider's job list before submitting again."
            ) from exc

        job_name = job.name
        terminal_states = {
            "JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED",
            "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED",
        }
        read_failures = 0
        while self._state_name(job) not in terminal_states:
            delay = self.poll_interval_seconds
            if read_failures:
                delay = max(delay, 2 ** (read_failures - 1))
            if time.monotonic() + delay >= deadline:
                raise GeminiBatchError(f"Polling deadline reached for {job_name}")
            time.sleep(delay)
            try:
                job = self._client.batches.get(name=job_name)
                read_failures = 0
            except Exception as exc:
                read_failures += 1
                code = getattr(exc, "code", getattr(exc, "status_code", None))
                transient = isinstance(exc, TimeoutError) or code in (429, 500, 502, 503, 504)
                if not transient or read_failures >= 3:
                    raise GeminiBatchError(f"Could not read Gemini batch {job_name}") from exc

        state = self._state_name(job)
        if state not in {"JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"}:
            raise GeminiBatchError(f"Gemini batch {job_name} ended in {state}: {job.error}")
        return job

    def _collect_results(self, job, requests, *, can_retry):
        # Inline results carry the request's metadata. Never infer identity
        # from return order when selecting a paid request for resubmission.
        by_key = {}
        responses = getattr(job.dest, "inlined_responses", None) or []
        for item in responses:
            key = (getattr(item, "metadata", None) or {}).get("key")
            by_key.setdefault(key, []).append(item)
        expected = {str(i) for i in range(len(requests))}
        complete = set(by_key) == expected and len(responses) == len(requests)

        retry = []
        for index, request in enumerate(requests):
            items = by_key.get(str(index), [])
            if len(items) != 1:
                request.error = GeminiBatchError(f"Missing or ambiguous item {index} in {job.name}")
                continue
            item = items[0]
            if item.response is not None and item.error is None:
                request.response = AIMessage(
                    content=item.response.text or "",
                    response_metadata={
                        "batch_job_name": job.name,
                        "model_name": getattr(item.response, "model_version", None),
                    },
                )
            elif (item.response is None and item.error is not None and complete and can_retry
                  and item.error.code in (8, 14, 429, 503)):
                # google.rpc RESOURCE_EXHAUSTED / UNAVAILABLE and their HTTP codes.
                retry.append(request)
            else:
                request.error = GeminiBatchError(
                    f"Gemini batch {job.name} item {index} failed: {item.error}"
                )
        return retry

    def _build_inline_request(
        self,
        messages: list[BaseMessage],
        schema: Any | None,
    ) -> dict[str, Any]:
        contents = []
        system_parts = []
        for message in messages:
            text = self._message_text(message)
            if isinstance(message, SystemMessage):
                system_parts.append({"text": text})
                continue
            role = "model" if isinstance(message, AIMessage) else "user"
            contents.append({"role": role, "parts": [{"text": text}]})

        config: dict[str, Any] = {"temperature": self.temperature}
        if system_parts:
            config["system_instruction"] = {"parts": system_parts}
        if self.model.startswith("gemini-3"):
            if self.thinking_level:
                config["thinking_config"] = {
                    "thinking_level": self.thinking_level,
                }
        elif self.thinking_budget is not None:
            config["thinking_config"] = {
                "thinking_budget": self.thinking_budget,
            }
        if schema is not None:
            config["response_mime_type"] = "application/json"
            config["response_schema"] = self._response_schema_for_gemini(schema)
        return {"contents": contents, "config": config}

    @staticmethod
    def _message_text(message: BaseMessage) -> str:
        content = message.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and block.get("text")
            )
        return json.dumps(content)

    @classmethod
    def _response_schema_for_gemini(cls, schema: Any) -> Any:
        if not hasattr(schema, "model_json_schema"):
            return schema

        json_schema = schema.model_json_schema()
        definitions = json_schema.get("$defs", {})
        return cls._inline_schema_refs_for_gemini(json_schema, definitions)

    @classmethod
    def _inline_schema_refs_for_gemini(
        cls,
        value: Any,
        definitions: dict[str, Any],
    ) -> Any:
        if isinstance(value, list):
            return [
                cls._inline_schema_refs_for_gemini(item, definitions)
                for item in value
            ]
        if not isinstance(value, dict):
            return value

        if "$ref" in value:
            ref_name = value["$ref"].split("/")[-1]
            resolved = cls._inline_schema_refs_for_gemini(
                definitions.get(ref_name, {}),
                definitions,
            )
            overlays = {
                key: cls._inline_schema_refs_for_gemini(item, definitions)
                for key, item in value.items()
                if key != "$ref"
            }
            if isinstance(resolved, dict):
                value = {**resolved, **overlays}
            else:
                value = overlays
        else:
            value = {
                key: cls._inline_schema_refs_for_gemini(item, definitions)
                for key, item in value.items()
                if key != "$defs"
            }

        enum_values = value.get("enum")
        if enum_values and any(not isinstance(item, str) for item in enum_values):
            value = {
                **value,
                "type": "string",
                "enum": [str(item) for item in enum_values],
            }
        return value

    @staticmethod
    def _state_name(job: Any) -> str:
        state = getattr(job, "state", None)
        return getattr(state, "name", str(state))


@dataclass
class _PendingOpenAIRequest:
    messages: list[BaseMessage]
    schema: Any | None
    event: threading.Event
    response: AIMessage | None = None
    error: BaseException | None = None


class OpenAIBatchChatModel(BaseChatModel):
    """LangChain-compatible OpenAI model backed by asynchronous batch jobs.

    Like ``GeminiBatchChatModel``, this collects calls that arrive within a
    short window and submits them as one OpenAI Batch API JSONL file. It is
    useful for non-urgent experiment runs where cost and rate-limit headroom
    matter more than latency.
    """

    model: str
    api_key: str = Field(repr=False, exclude=True)
    temperature: float | None = None
    reasoning_effort: str | None = None
    prompt_cache_key: str | None = None
    prompt_cache_retention: str | None = None
    batch_window_seconds: float = 0.25
    poll_interval_seconds: float = 30.0
    timeout_seconds: float = 86400.0

    _client: Any = PrivateAttr()
    _pending: list[_PendingOpenAIRequest] = PrivateAttr(default_factory=list)
    _pending_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    _timer_active: bool = PrivateAttr(default=False)

    def __init__(self, **data: Any) -> None:
        injected_client = data.pop("client", None)
        super().__init__(**data)
        if injected_client is not None:
            self._client = injected_client
            return
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "openai is required when GPT_BATCH_ENABLED=true"
            ) from exc
        self._client = OpenAI(api_key=self.api_key)

    @property
    def _llm_type(self) -> str:
        return "openai-batch"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if stop:
            raise ValueError("OpenAI batch mode does not currently support stop sequences")
        message = self._submit(messages, schema=None)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def with_structured_output(
        self,
        schema: Any,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Any:
        if kwargs:
            unsupported = ", ".join(sorted(kwargs))
            raise ValueError(
                f"Unsupported structured-output options in OpenAI batch mode: {unsupported}"
            )
        parent = self

        class OpenAIBatchStructuredOutput:
            def invoke(self, messages: Any, **invoke_kwargs: Any) -> Any:
                if invoke_kwargs:
                    unsupported = ", ".join(sorted(invoke_kwargs))
                    raise ValueError(
                        f"Unsupported invoke options in OpenAI batch mode: {unsupported}"
                    )
                normalized = parent._convert_input(messages).to_messages()
                raw = parent._submit(normalized, schema=schema)
                parsing_error = None
                parsed = None
                try:
                    parsed = schema.model_validate_json(parent._message_text(raw))
                except Exception as exc:
                    parsing_error = exc
                    if not include_raw:
                        raise
                if include_raw:
                    return {
                        "parsed": parsed,
                        "raw": raw,
                        "parsing_error": parsing_error,
                    }
                return parsed

        return OpenAIBatchStructuredOutput()

    def _submit(
        self,
        messages: list[BaseMessage],
        schema: Any | None,
    ) -> AIMessage:
        pending = _PendingOpenAIRequest(
            messages=list(messages),
            schema=schema,
            event=threading.Event(),
        )
        with self._pending_lock:
            self._pending.append(pending)
            if not self._timer_active:
                self._timer_active = True
                threading.Thread(target=self._flush_after_window, daemon=True).start()

        pending.event.wait()
        if pending.error is not None:
            raise pending.error
        if pending.response is None:
            raise RuntimeError("OpenAI batch request completed without a response")
        return pending.response

    def _flush_after_window(self) -> None:
        time.sleep(self.batch_window_seconds)
        with self._pending_lock:
            requests = self._pending
            self._pending = []
            self._timer_active = False

        try:
            self._run_batch(requests)
        except BaseException as exc:
            for request in requests:
                request.error = exc
        finally:
            for request in requests:
                request.event.set()

        with self._pending_lock:
            if self._pending and not self._timer_active:
                self._timer_active = True
                threading.Thread(target=self._flush_after_window, daemon=True).start()

    def _run_batch(self, requests: list[_PendingOpenAIRequest]) -> None:
        if not requests:
            return

        custom_ids = [f"request-{index}" for index in range(len(requests))]
        jsonl_lines = [
            json.dumps(
                {
                    "custom_id": custom_id,
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": self._build_chat_completion_body(
                        request.messages,
                        request.schema,
                    ),
                }
            )
            for custom_id, request in zip(custom_ids, requests)
        ]
        uploaded_file = self._upload_batch_input(jsonl_lines)
        batch = self._client.batches.create(
            input_file_id=uploaded_file.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            metadata={"source": "llm-personality-stability"},
        )
        deadline = time.monotonic() + self.timeout_seconds
        terminal_states = {"completed", "failed", "expired", "cancelled"}

        while batch.status not in terminal_states:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"OpenAI batch job {batch.id} exceeded "
                    f"{self.timeout_seconds:g} seconds"
                )
            time.sleep(self.poll_interval_seconds)
            batch = self._client.batches.retrieve(batch.id)

        if batch.status != "completed":
            raise RuntimeError(
                f"OpenAI batch job {batch.id} ended in {batch.status}: "
                f"{getattr(batch, 'errors', None)}"
            )

        requests_by_id = dict(zip(custom_ids, requests))
        output_file_id = getattr(batch, "output_file_id", None)
        if output_file_id:
            self._apply_batch_output(
                self._download_file_text(output_file_id),
                requests_by_id,
                batch.id,
            )

        error_file_id = getattr(batch, "error_file_id", None)
        if error_file_id:
            self._apply_batch_errors(
                self._download_file_text(error_file_id),
                requests_by_id,
                batch.id,
            )

        for custom_id, request in requests_by_id.items():
            if request.response is None and request.error is None:
                request.error = RuntimeError(
                    f"OpenAI batch job {batch.id} did not return a result for {custom_id}"
                )

    def _build_chat_completion_body(
        self,
        messages: list[BaseMessage],
        schema: Any | None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [self._message_to_openai(message) for message in messages],
        }
        if self.temperature is not None and not _model_omits_temperature(self.model):
            body["temperature"] = self.temperature
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if self.prompt_cache_key:
            body["prompt_cache_key"] = self.prompt_cache_key
        if self.prompt_cache_retention:
            body["prompt_cache_retention"] = self.prompt_cache_retention
        if schema is not None:
            body["response_format"] = self._response_format_for_openai(schema)
        return body

    def _upload_batch_input(self, jsonl_lines: list[str]) -> Any:
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                suffix=".jsonl",
                delete=False,
            ) as handle:
                temp_path = handle.name
                handle.write("\n".join(jsonl_lines))
                handle.write("\n")

            with open(temp_path, "rb") as handle:
                return self._client.files.create(file=handle, purpose="batch")
        finally:
            if temp_path:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass

    def _download_file_text(self, file_id: str) -> str:
        response = self._client.files.content(file_id)
        if hasattr(response, "text"):
            return response.text
        if hasattr(response, "content"):
            content = response.content
            if isinstance(content, bytes):
                return content.decode("utf-8")
            return str(content)
        if hasattr(response, "read"):
            content = response.read()
            if isinstance(content, bytes):
                return content.decode("utf-8")
            return str(content)
        return str(response)

    def _apply_batch_output(
        self,
        output_text: str,
        requests_by_id: dict[str, _PendingOpenAIRequest],
        batch_id: str,
    ) -> None:
        for line in output_text.splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            custom_id = item.get("custom_id")
            request = requests_by_id.get(custom_id)
            if request is None:
                continue
            if item.get("error"):
                request.error = RuntimeError(
                    f"OpenAI batch request {custom_id} failed: {item['error']}"
                )
                continue

            response = item.get("response") or {}
            status_code = response.get("status_code")
            body = response.get("body") or {}
            if status_code and status_code >= 400:
                request.error = RuntimeError(
                    f"OpenAI batch request {custom_id} returned HTTP {status_code}: {body}"
                )
                continue

            try:
                choice = body["choices"][0]
                content = choice["message"].get("content") or ""
            except (KeyError, IndexError, TypeError) as exc:
                request.error = RuntimeError(
                    f"OpenAI batch request {custom_id} returned an unexpected body: {body}: {exc}"
                )
                continue

            request.response = AIMessage(
                content=self._content_text(content),
                response_metadata={
                    "batch_id": batch_id,
                    "request_id": response.get("request_id"),
                    "model_name": body.get("model"),
                    "usage": body.get("usage"),
                },
            )

    def _apply_batch_errors(
        self,
        error_text: str,
        requests_by_id: dict[str, _PendingOpenAIRequest],
        batch_id: str,
    ) -> None:
        for line in error_text.splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            custom_id = item.get("custom_id")
            request = requests_by_id.get(custom_id)
            if request is not None and request.response is None:
                request.error = RuntimeError(
                    f"OpenAI batch request {custom_id} in job {batch_id} failed: "
                    f"{item.get('error') or item}"
                )

    @staticmethod
    def _message_text(message: BaseMessage) -> str:
        return OpenAIBatchChatModel._content_text(message.content)

    @staticmethod
    def _content_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and block.get("text")
            )
        return json.dumps(content)

    @classmethod
    def _message_to_openai(cls, message: BaseMessage) -> dict[str, str]:
        if isinstance(message, SystemMessage):
            role = "system"
        elif isinstance(message, AIMessage):
            role = "assistant"
        else:
            role = "user"
        return {"role": role, "content": cls._message_text(message)}

    @staticmethod
    def _response_format_for_openai(schema: Any) -> dict[str, Any]:
        if not hasattr(schema, "model_json_schema"):
            return {"type": "json_object"}
        schema_name = _schema_name(schema)
        return {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "schema": schema.model_json_schema(),
            },
        }


def _model_omits_temperature(model: str) -> bool:
    model_id = model.split("/")[-1].lower()
    return model_id.startswith(("gpt-5", "o1", "o3", "o4"))


def _schema_name(schema: Any) -> str:
    raw_name = getattr(schema, "__name__", "structured_response")
    cleaned = "".join(
        character if character.isalnum() or character in {"_", "-"} else "_"
        for character in raw_name
    )
    return (cleaned or "structured_response")[:64]


# ============================================================================
# Model factory functions - Each handles instantiation of a specific provider
# ============================================================================

def create_gemini_llm(cfg: Config) -> BaseChatModel:
    """Create a ChatGoogleGenerativeAI instance for Gemini models.

    Args:
        cfg: Configuration object with Gemini settings

    Returns:
        ChatGoogleGenerativeAI instance
    """
    if not cfg.gemini_api_key:
        raise ValueError(f"LLM_PROVIDER={cfg.llm_provider} requires GEMINI_API_KEY.")

    if cfg.gemini_batch_enabled:
        return GeminiBatchChatModel(
            model=cfg.gemini_model,
            api_key=cfg.gemini_api_key,
            temperature=cfg.gemini_temperature,
            thinking_level=cfg.gemini_thinking_level,
            thinking_budget=cfg.gemini_thinking_budget,
            batch_window_seconds=cfg.gemini_batch_window_seconds,
            poll_interval_seconds=cfg.gemini_batch_poll_interval_seconds,
            timeout_seconds=cfg.gemini_batch_timeout_seconds,
        )

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as error:
        raise ImportError(
            f"LLM_PROVIDER={cfg.llm_provider} requires langchain-google-genai. "
            "Install it with pip install langchain-google-genai."
        ) from error

    kwargs = {
        "model": cfg.gemini_model,
        "temperature": cfg.gemini_temperature,
        "google_api_key": cfg.gemini_api_key,
    }

    # Pass appropriate thinking parameter based on model version
    if cfg.gemini_model.startswith("gemini-3"):
        # Gemini 3+: use thinking_level if set
        if cfg.gemini_thinking_level:
            kwargs["thinking_level"] = cfg.gemini_thinking_level
    else:
        # Gemini 2.5 and earlier: use thinking_budget
        if cfg.gemini_thinking_budget is not None:
            kwargs["thinking_budget"] = cfg.gemini_thinking_budget

    return ChatGoogleGenerativeAI(**kwargs)


def _openai_model_kwargs(
    *,
    prompt_cache_key: str | None,
    prompt_cache_retention: str | None,
) -> dict[str, Any]:
    model_kwargs: dict[str, Any] = {}
    if prompt_cache_key:
        model_kwargs["prompt_cache_key"] = prompt_cache_key
    if prompt_cache_retention:
        model_kwargs["prompt_cache_retention"] = prompt_cache_retention
    return model_kwargs


def create_gpt_llm(cfg: Config) -> BaseChatModel:
    """Create an OpenAI-backed chat model.

    Args:
        cfg: Configuration object with OpenAI settings

    Returns:
        ChatOpenAI/OpenAIBatchChatModel instance
    """
    if not cfg.gpt_api_key:
        raise ValueError(f"LLM_PROVIDER={cfg.llm_provider} requires OPENAI_API_KEY/GPT_API_KEY.")

    if cfg.gpt_batch_enabled:
        return OpenAIBatchChatModel(
            model=cfg.gpt_model,
            api_key=cfg.gpt_api_key,
            temperature=cfg.gpt_temperature,
            reasoning_effort=cfg.gpt_reasoning_effort,
            prompt_cache_key=cfg.gpt_prompt_cache_key,
            prompt_cache_retention=cfg.gpt_prompt_cache_retention,
            batch_window_seconds=cfg.gpt_batch_window_seconds,
            poll_interval_seconds=cfg.gpt_batch_poll_interval_seconds,
            timeout_seconds=cfg.gpt_batch_timeout_seconds,
        )

    try:
        from langchain_openai import ChatOpenAI
    except ImportError as error:
        raise ImportError(
            f"LLM_PROVIDER={cfg.llm_provider} requires langchain-openai. "
            "Install it with pip install langchain-openai."
        ) from error

    kwargs: dict[str, Any] = {
        "model": cfg.gpt_model,
        "api_key": cfg.gpt_api_key,
    }
    if cfg.gpt_temperature is not None and not _model_omits_temperature(cfg.gpt_model):
        kwargs["temperature"] = cfg.gpt_temperature
    if cfg.gpt_reasoning_effort:
        kwargs["reasoning_effort"] = cfg.gpt_reasoning_effort

    model_kwargs = _openai_model_kwargs(
        prompt_cache_key=cfg.gpt_prompt_cache_key,
        prompt_cache_retention=cfg.gpt_prompt_cache_retention,
    )
    if model_kwargs:
        kwargs["model_kwargs"] = model_kwargs

    return ChatOpenAI(**kwargs)


def create_openrouter_llm(cfg: Config) -> BaseChatModel:
    """Create a ChatOpenAI-compatible instance pointed at OpenRouter."""
    if not cfg.openrouter_api_key:
        raise ValueError(f"LLM_PROVIDER={cfg.llm_provider} requires OPENROUTER_API_KEY.")

    try:
        from langchain_openai import ChatOpenAI
    except ImportError as error:
        raise ImportError(
            f"LLM_PROVIDER={cfg.llm_provider} requires langchain-openai. "
            "Install it with pip install langchain-openai."
        ) from error

    default_headers: dict[str, str] = {}
    if cfg.openrouter_site_url:
        default_headers["HTTP-Referer"] = cfg.openrouter_site_url
    if cfg.openrouter_app_name:
        default_headers["X-OpenRouter-Title"] = cfg.openrouter_app_name
    if cfg.openrouter_session_id:
        default_headers["x-session-id"] = cfg.openrouter_session_id

    kwargs: dict[str, Any] = {
        "model": cfg.openrouter_model,
        "api_key": cfg.openrouter_api_key,
        "base_url": "https://openrouter.ai/api/v1",
        "timeout": (10.0, 300.0),
    }
    if cfg.openrouter_temperature is not None:
        kwargs["temperature"] = cfg.openrouter_temperature
    if default_headers:
        kwargs["default_headers"] = default_headers

    # OpenRouter otherwise may route a structured-output request to a provider
    # that ignores ``response_format`` and returns ordinary text. Requiring all
    # request parameters makes those calls use only compatible providers.
    extra_body: dict[str, Any] = {
        "provider": {"require_parameters": True},
    }
    if cfg.openrouter_reasoning_effort:
        extra_body["reasoning"] = {"effort": cfg.openrouter_reasoning_effort}
    elif cfg.openrouter_reasoning_enabled is False:
        extra_body["reasoning"] = {"enabled": False}
    kwargs["extra_body"] = extra_body

    return ChatOpenAI(**kwargs)


def create_claude_llm(cfg: Config) -> BaseChatModel:
    """Create a ChatAnthropic instance for Claude models.

    Args:
        cfg: Configuration object with Claude settings

    Returns:
        ChatAnthropic instance
    """
    if not cfg.claude_api_key:
        raise ValueError(f"LLM_PROVIDER={cfg.llm_provider} requires CLAUDE_API_KEY.")

    try:
        from langchain_anthropic import ChatAnthropic
    except ImportError as error:
        raise ImportError(
            f"LLM_PROVIDER={cfg.llm_provider} requires langchain-anthropic. "
            "Install it with pip install langchain-anthropic."
        ) from error

    options = {} if cfg.claude_temperature is None else {"temperature": cfg.claude_temperature}
    return ChatAnthropic(model=cfg.claude_model, api_key=cfg.claude_api_key, **options)


# ============================================================================
# Main factory function
# ============================================================================

def get_llm(cfg: Config) -> BaseChatModel:
    """Get a LangChain chat model based on configuration.

    Dispatches to the appropriate model factory based on LLM_PROVIDER setting.
    Only the mock provider constructs a MockChatModel.

    Args:
        cfg: Configuration object with LLM settings

    Returns:
        Chat model instance (ChatGoogleGenerativeAI, ChatOpenAI, ChatAnthropic, or MockChatModel)

    Example:
        >>> cfg = Config.from_env()
        >>> llm = get_llm(cfg)
        >>> llm.invoke([HumanMessage(content="Hello!")])
    """
    # Dispatch to provider-specific factory
    provider = canonical_provider(cfg.llm_provider)
    if provider == "gemini":
        return create_gemini_llm(cfg)
    elif provider == "openai":
        return create_gpt_llm(cfg)
    elif provider == "openrouter":
        return create_openrouter_llm(cfg)
    elif provider == "anthropic":
        return create_claude_llm(cfg)
    elif provider == "mock":
        return MockChatModel()
    else:
        raise ValueError(f"Unknown LLM_PROVIDER {cfg.llm_provider!r}.")


def get_text(response: Any) -> str:
    """Extract text content from an LLM response.

    Handles various response types from different LLM providers.

    Args:
        response: LLM response (AIMessage, string, or other)

    Returns:
        String content of the response
    """
    if isinstance(response, AIMessage):
        return response.content
    elif isinstance(response, str):
        return response
    elif hasattr(response, "content"):
        return response.content
    else:
        return str(response)
