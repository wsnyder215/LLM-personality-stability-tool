import threading
from enum import IntEnum
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pytest
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from ai_in_loop.llm import GeminiBatchChatModel, GeminiBatchError, _PendingGeminiRequest
from ai_in_loop.tools import invoke_structured_output


class _FakeBatches:
    def __init__(self, response_texts):
        self.response_texts = response_texts
        self.create_calls = []

    def create(self, **kwargs):
        self.create_calls.append(kwargs)
        responses = [
            SimpleNamespace(
                response=SimpleNamespace(text=text, model_version="test-model"),
                error=None,
                metadata=request["metadata"],
            )
            for text, request in zip(self.response_texts, kwargs["src"])
        ]
        return SimpleNamespace(
            name="batches/test",
            state=SimpleNamespace(name="JOB_STATE_SUCCEEDED"),
            dest=SimpleNamespace(inlined_responses=responses),
            error=None,
        )

    def get(self, **kwargs):
        raise AssertionError("A completed fake job should not be polled")


class _FakeClient:
    def __init__(self, response_texts):
        self.batches = _FakeBatches(response_texts)


class _UnavailableError(RuntimeError):
    status_code = 503


class _FlakyBatches(_FakeBatches):
    def __init__(self, response_texts, failures):
        super().__init__(response_texts)
        self.failures = failures
        self.create_attempts = 0

    def create(self, **kwargs):
        self.create_attempts += 1
        if self.failures:
            self.failures -= 1
            raise _UnavailableError("503 UNAVAILABLE")
        return super().create(**kwargs)


class _InlineFlakyBatches(_FakeBatches):
    def __init__(self, response_texts):
        super().__init__(response_texts)
        self.create_attempts = 0

    def create(self, **kwargs):
        self.create_attempts += 1
        if self.create_attempts == 1:
            return SimpleNamespace(
                name="batches/test",
                state=SimpleNamespace(name="JOB_STATE_SUCCEEDED"),
                dest=SimpleNamespace(
                    inlined_responses=[
                        SimpleNamespace(
                            response=None,
                            error=SimpleNamespace(code=14, message="UNAVAILABLE"),
                            metadata=kwargs["src"][0]["metadata"],
                        )
                    ]
                ),
                error=None,
            )
        return super().create(**kwargs)


def _batch_model(response_texts):
    with patch("google.genai.Client", return_value=_FakeClient(response_texts)) as client:
        model = GeminiBatchChatModel(
            model="gemini-2.5-flash",
            api_key="test-key",
            batch_window_seconds=0.05,
            poll_interval_seconds=0.01,
            timeout_seconds=60,
        )
    assert client.call_args.kwargs["http_options"]["retry_options"]["attempts"] == 1
    return model


class GeminiBatchChatModelTests(unittest.TestCase):
    @patch("ai_in_loop.llm.time.sleep", return_value=None)
    def test_ambiguous_create_failure_is_not_replayed_by_measurement(self, _sleep):
        model = _batch_model(["recovered"])
        model._client.batches = _FlakyBatches(["recovered"], failures=2)

        class ScoreResult(BaseModel):
            score: int

        structured = model.with_structured_output(ScoreResult, include_raw=True)
        with self.assertRaisesRegex(GeminiBatchError, "not confirmed"):
            invoke_structured_output(structured, [HumanMessage(content="request")],
                                     operation="test", max_attempts=3)
        self.assertEqual(model._client.batches.create_attempts, 1)

    @patch("ai_in_loop.llm.time.sleep", return_value=None)
    def test_transient_inline_failure_retries_only_failed_request(self, _sleep):
        model = _batch_model(["recovered"])
        model._client.batches = _InlineFlakyBatches(["recovered"])

        result = model.invoke([HumanMessage(content="request")])

        self.assertEqual(result.content, "recovered")
        self.assertEqual(model._client.batches.create_attempts, 2)

    def test_concurrent_invocations_share_one_batch_job(self):
        model = _batch_model(["first response", "second response"])
        barrier = threading.Barrier(3)
        results = [None, None]

        def invoke(index):
            barrier.wait()
            results[index] = model.invoke(
                [HumanMessage(content=f"request {index}")]
            ).content

        threads = [
            threading.Thread(target=invoke, args=(index,))
            for index in range(2)
        ]
        for thread in threads:
            thread.start()
        barrier.wait()
        for thread in threads:
            thread.join(timeout=2)

        self.assertEqual(
            sorted(results),
            ["first response", "second response"],
        )
        self.assertEqual(len(model._client.batches.create_calls), 1)
        submitted = model._client.batches.create_calls[0]["src"]
        self.assertEqual(len(submitted), 2)
        self.assertEqual(
            {
                request["contents"][0]["parts"][0]["text"]
                for request in submitted
            },
            {"request 0", "request 1"},
        )

    def test_structured_output_matches_langchain_include_raw_contract(self):
        class ScoreResult(BaseModel):
            score: int

        model = _batch_model(['{"score": 4}'])
        structured = model.with_structured_output(ScoreResult, include_raw=True)

        result = structured.invoke([HumanMessage(content="Return a score")])

        self.assertEqual(result["parsed"], ScoreResult(score=4))
        self.assertIsNone(result["parsing_error"])
        self.assertEqual(result["raw"].content, '{"score": 4}')
        request_config = model._client.batches.create_calls[0]["src"][0]["config"]
        self.assertEqual(request_config["response_mime_type"], "application/json")
        self.assertEqual(
            request_config["response_schema"],
            ScoreResult.model_json_schema(),
        )

    def test_structured_output_converts_numeric_enums_for_gemini_schema(self):
        class Score(IntEnum):
            low = 1
            high = 2

        class ScoreResult(BaseModel):
            score: Score

        model = _batch_model(['{"score": "2"}'])
        structured = model.with_structured_output(ScoreResult, include_raw=True)

        result = structured.invoke([HumanMessage(content="Return a score")])

        self.assertEqual(result["parsed"], ScoreResult(score=Score.high))
        request_config = model._client.batches.create_calls[0]["src"][0]["config"]
        self.assertEqual(
            request_config["response_schema"]["properties"]["score"]["enum"],
            ["1", "2"],
        )
        self.assertEqual(
            request_config["response_schema"]["properties"]["score"]["type"],
            "string",
        )
        self.assertNotIn("$defs", request_config["response_schema"])



def _pending(text):
    return _PendingGeminiRequest([HumanMessage(content=text)], None, threading.Event())


def _reply_batch(name, items):
    return SimpleNamespace(name=name, state=SimpleNamespace(name="JOB_STATE_SUCCEEDED"),
                           dest=SimpleNamespace(inlined_responses=items))


def _inline(key, *, text=None, code=None):
    from google.genai import types
    return SimpleNamespace(
        metadata={"key": key},
        response=None if text is None else SimpleNamespace(text=text),
        error=None if code is None else types.JobError(code=code, message="injected failure"),
    )


def test_mixed_reordered_results_resubmit_only_confirmed_transient_item():
    model = _batch_model([])
    requests = [_pending("keep"), _pending("retry"), _pending("invalid")]
    first = _reply_batch("batches/1", [
        _inline("2", code=3), _inline("1", code=14), _inline("0", text="original"),
    ])
    second = _reply_batch("batches/2", [_inline("0", text="recovered")])
    with patch.object(model._client.batches, "create", side_effect=[first, second]) as create:
        with patch("ai_in_loop.llm.time.sleep"):
            model._run_batch(requests)
    assert [r["contents"][0]["parts"][0]["text"] for r in create.call_args.kwargs["src"]] == ["retry"]
    assert requests[0].response.content == "original"
    assert requests[0].response.response_metadata["batch_job_name"] == "batches/1"
    assert requests[1].response.content == "recovered"
    assert isinstance(requests[2].error, GeminiBatchError)


def test_ambiguous_retry_submission_preserves_previously_completed_items():
    model = _batch_model([])
    keep, retry = _pending("keep"), _pending("retry")
    model._pending.extend([keep, retry])
    first = _reply_batch("batches/1", [_inline("1", code=8), _inline("0", text="original")])
    with patch.object(model._client.batches, "create", side_effect=[first, TimeoutError()]) as create:
        with patch("ai_in_loop.llm.time.sleep"):
            model._flush_after_window()
    assert create.call_count == 2
    assert keep.error is None and keep.response.content == "original"
    assert isinstance(retry.error, GeminiBatchError) and retry.response is None
    assert keep.event.is_set() and retry.event.is_set()


def test_unmatched_items_do_not_trigger_paid_retries():
    model = _batch_model([])
    first = _reply_batch("batches/1", [
        _inline("unknown", code=14), _inline("1", code=14), _inline("0", text="known"),
    ])
    requests = [_pending("known"), _pending("failed"), _pending("missing")]
    with patch.object(model._client.batches, "create", return_value=first) as create:
        model._run_batch(requests)
    assert create.call_count == 1
    assert requests[0].response.content == "known"
    assert all(isinstance(r.error, GeminiBatchError) for r in requests[1:])


def test_persistent_inline_failure_has_one_retry_budget_across_layers():
    class ScoreResult(BaseModel):
        score: int

    model = _batch_model([])
    first = _reply_batch("batches/1", [_inline("0", code=14)])
    with patch.object(model._client.batches, "create", return_value=first) as create:
        with patch("ai_in_loop.llm.time.sleep"):
            with pytest.raises(GeminiBatchError):
                invoke_structured_output(model.with_structured_output(ScoreResult, include_raw=True),
                                         [HumanMessage(content="request")], operation="test")
    assert create.call_count == 3


def test_transient_poll_error_reads_the_same_job():
    model = _batch_model([])
    first = SimpleNamespace(name="batches/poll", state=SimpleNamespace(name="JOB_STATE_RUNNING"))
    completed = _reply_batch(first.name, [_inline("0", text="ok")])
    error = RuntimeError("service unavailable")
    error.code = 503
    with patch.object(model._client.batches, "create", return_value=first) as create:
        with patch.object(model._client.batches, "get", side_effect=[error, completed]) as get:
            with patch("ai_in_loop.llm.time.sleep"):
                assert model.invoke("hello").content == "ok"
    assert create.call_count == 1
    assert [call.kwargs["name"] for call in get.call_args_list] == [first.name] * 2


def test_unparseable_completed_response_does_not_repeat_generation():
    class ScoreResult(BaseModel):
        score: int

    model = _batch_model(["unparseable"])
    with pytest.raises(GeminiBatchError, match="could not be parsed"):
        invoke_structured_output(
            model.with_structured_output(ScoreResult, include_raw=True),
            [HumanMessage(content="request")], operation="test", schema=ScoreResult,
        )
    assert len(model._client.batches.create_calls) == 1


def test_poll_failure_stops_with_job_name_and_one_creation():
    model = _batch_model([])
    job = SimpleNamespace(name="batches/accepted", state=SimpleNamespace(name="JOB_STATE_RUNNING"))
    with patch.object(model._client.batches, "create", return_value=job) as create:
        with patch.object(model._client.batches, "get", side_effect=TimeoutError()) as get:
            with patch("ai_in_loop.llm.time.sleep"):
                with pytest.raises(GeminiBatchError, match="batches/accepted"):
                    model.invoke("hello")
    assert create.call_count == 1
    assert get.call_count == 3
