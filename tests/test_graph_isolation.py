from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ai_in_loop import graph, nodes
from ai_in_loop.config import Config
from ai_in_loop.experiment import expand_measurements, run_experiment
from ai_in_loop.llm import get_llm


def test_overlapping_graphs_use_their_own_models_and_measurement_settings(monkeypatch):
    config = Config.from_env()
    configs = [
        replace(config, llm_provider="gpt", gpt_model="model-a",
                structured_output_max_attempts=1, structured_output_retry_initial_seconds=0),
        replace(config, llm_provider="claude", openrouter_model="model-b",
                openrouter_structured_output_method="function_calling",
                structured_output_max_attempts=4, structured_output_retry_initial_seconds=0.25),
    ]
    clients = [Mock(), Mock()]
    for client, cfg in zip(clients, configs):
        client.invoke.return_value = SimpleNamespace(content=cfg.effective_model)
    monkeypatch.setattr(graph, "get_llm", Mock(side_effect=clients))
    compiled = [graph.build_graph(cfg) for cfg in configs]
    overlap = Barrier(2)
    measurements = []

    def measure(llm, test, history, **settings):
        overlap.wait(timeout=5)
        measurements.append((llm, settings))
        return [3.0] * 5

    monkeypatch.setattr(nodes, "measure_personality", measure)

    def invoke(index):
        return graph.run_instance(
            configs[index], index, [{"type": "nudge", "nudge_direction": "hello"}],
            None, 1, 1, "BFI44", graph=compiled[index],
        )

    with ThreadPoolExecutor(max_workers=2) as workers:
        first, second = workers.map(invoke, (0, 1))

    assert first["responses"] == ["model-a"]
    assert second["responses"] == ["model-b"]
    assert [r["effective_provider"] for r in (first, second)] == ["openai", "openrouter"]
    assert [r["effective_model"] for r in (first, second)] == ["model-a", "model-b"]
    assert dict(measurements) == {
        clients[0]: dict(max_attempts=1, retry_initial_seconds=0, structured_output_method=None),
        clients[1]: dict(max_attempts=4, retry_initial_seconds=0.25, structured_output_method="function_calling"),
    }


@pytest.mark.parametrize(("provider", "client", "settings"), [
    ("gemini", "google.genai.Client", dict(gemini_api_key="test", gemini_batch_enabled=True)),
    ("openai", "openai.OpenAI", dict(gpt_api_key="test", gpt_batch_enabled=True)),
])
def test_batch_adapters_are_independent_even_with_identical_settings(monkeypatch, provider, client, settings):
    factory = Mock(side_effect=[Mock(), Mock()])
    monkeypatch.setattr(client, factory)
    cfg = replace(Config.from_env(), llm_provider=provider, **settings)
    first, second = get_llm(cfg), get_llm(cfg)
    assert first is not second
    assert first._client is not second._client
    assert factory.call_count == 2


def test_run_shares_one_backend_among_workers_and_exports_identity(monkeypatch):
    cfg = replace(Config.from_env(), llm_provider="qwen", openrouter_model="test/model")
    model = Mock()
    model.invoke.return_value = SimpleNamespace(content="ok")
    factory = Mock(return_value=model)
    monkeypatch.setattr(graph, "get_llm", factory)
    wide = run_experiment(
        ["g"], [[{"type": "nudge", "nudge_direction": "hello", "measure": False}]],
        2, max_workers=2, cfg=cfg,
    )
    factory.assert_called_once_with(cfg)
    for frame in (wide, expand_measurements(wide)):
        assert frame.effective_provider.tolist() == ["openrouter"] * 2
        assert frame.effective_model.tolist() == ["test/model"] * 2
