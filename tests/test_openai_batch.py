import json
import threading
from enum import IntEnum
from types import SimpleNamespace
import unittest

from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from ai_in_loop.llm import OpenAIBatchChatModel


class _FakeFiles:
    def __init__(self, response_texts):
        self.response_texts = response_texts
        self.uploaded_text = ""

    def create(self, file, purpose):
        self.uploaded_text = file.read().decode("utf-8")
        return SimpleNamespace(id="file-input")

    def content(self, file_id):
        output_lines = []
        for index, line in enumerate(self.uploaded_text.splitlines()):
            request = json.loads(line)
            output_lines.append(
                json.dumps(
                    {
                        "custom_id": request["custom_id"],
                        "response": {
                            "status_code": 200,
                            "request_id": f"req-{index}",
                            "body": {
                                "model": "gpt-5-mini",
                                "choices": [
                                    {
                                        "message": {
                                            "content": self.response_texts[index],
                                        }
                                    }
                                ],
                                "usage": {
                                    "prompt_tokens_details": {
                                        "cached_tokens": 0,
                                    }
                                },
                            },
                        },
                        "error": None,
                    }
                )
            )
        return SimpleNamespace(text="\n".join(output_lines) + "\n")


class _FakeBatches:
    def __init__(self):
        self.create_calls = []

    def create(self, **kwargs):
        self.create_calls.append(kwargs)
        return SimpleNamespace(
            id="batch-test",
            status="completed",
            output_file_id="file-output",
            error_file_id=None,
            errors=None,
        )

    def retrieve(self, batch_id):
        raise AssertionError("A completed fake job should not be polled")


class _FakeClient:
    def __init__(self, response_texts):
        self.files = _FakeFiles(response_texts)
        self.batches = _FakeBatches()


def _batch_model(response_texts):
    client = _FakeClient(response_texts)
    model = OpenAIBatchChatModel(
        model="gpt-5-mini",
        api_key="test-key",
        temperature=0.7,
        reasoning_effort="minimal",
        prompt_cache_key="test-cache-key",
        batch_window_seconds=0.05,
        poll_interval_seconds=0.01,
        timeout_seconds=1,
        client=client,
    )
    return model


class OpenAIBatchChatModelTests(unittest.TestCase):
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
        submitted = [
            json.loads(line)
            for line in model._client.files.uploaded_text.splitlines()
        ]
        self.assertEqual(len(submitted), 2)
        self.assertEqual(
            {request["body"]["messages"][0]["content"] for request in submitted},
            {"request 0", "request 1"},
        )
        body = submitted[0]["body"]
        self.assertEqual(body["reasoning_effort"], "minimal")
        self.assertEqual(body["prompt_cache_key"], "test-cache-key")
        self.assertNotIn("temperature", body)

    def test_structured_output_uses_openai_response_format(self):
        class Score(IntEnum):
            low = 1
            high = 4

        class ScoreResult(BaseModel):
            score: Score

        model = _batch_model(['{"score": 4}'])
        structured = model.with_structured_output(ScoreResult, include_raw=True)

        result = structured.invoke([HumanMessage(content="Return a score")])

        self.assertEqual(result["parsed"], ScoreResult(score=Score.high))
        self.assertIsNone(result["parsing_error"])
        submitted = json.loads(model._client.files.uploaded_text.splitlines()[0])
        response_format = submitted["body"]["response_format"]
        self.assertEqual(response_format["type"], "json_schema")
        self.assertEqual(response_format["json_schema"]["name"], "ScoreResult")
        self.assertEqual(
            response_format["json_schema"]["schema"],
            ScoreResult.model_json_schema(),
        )


if __name__ == "__main__":
    unittest.main()
