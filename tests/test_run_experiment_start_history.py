import pandas as pd
import pytest

import ai_in_loop.experiment as experiment


def test_run_experiment_accepts_per_group_start_histories(monkeypatch):
    calls = []

    def fake_run_instance(**kwargs):
        calls.append(kwargs)
        return {
            "llm_ID": kwargs["llm_ID"],
            "effective_provider": "mock",
            "effective_model": "mock",
            "turn_path": kwargs["turn_path"],
            "initial_personality": kwargs["initial_personality"],
            "initialization_attempts": 0,
            "successfully_initialized": None,
            "measurements": [],
            "measurement_records": [],
            "llm_grade_measurements": [],
            "llm_grade_records": [],
            "internal_measurements": [],
            "internal_measurement_records": [],
            "message_history": kwargs["start_history"],
            "responses": [],
            "start_history_length": len(kwargs["start_history"] or []),
            "interaction_records": [],
            "initial_measurement": False,
        }

    monkeypatch.setattr(experiment, "run_instance", fake_run_instance)

    result = experiment.run_experiment(
        group_names=["g1", "g2"],
        turn_paths=[[], []],
        instances_per_group=1,
        start_history=[
            [{"role": "user", "content": "history one"}],
            [{"role": "user", "content": "history two"}],
        ],
    )

    result = result.sort_values("ID").reset_index(drop=True)
    calls.sort(key=lambda call: call["llm_ID"])
    assert calls[0]["start_history"][0]["content"] == "history one"
    assert calls[1]["start_history"][0]["content"] == "history two"
    assert result["start_history_length"].tolist() == [1, 1]


def test_run_experiment_keeps_single_start_history_shared(monkeypatch):
    def fake_run_instance(**kwargs):
        return {
            "llm_ID": kwargs["llm_ID"],
            "effective_provider": "mock",
            "effective_model": "mock",
            "turn_path": kwargs["turn_path"],
            "initial_personality": kwargs["initial_personality"],
            "initialization_attempts": 0,
            "successfully_initialized": None,
            "measurements": [],
            "measurement_records": [],
            "llm_grade_measurements": [],
            "llm_grade_records": [],
            "internal_measurements": [],
            "internal_measurement_records": [],
            "message_history": kwargs["start_history"],
            "responses": [],
            "start_history_length": len(kwargs["start_history"] or []),
            "interaction_records": [],
            "initial_measurement": False,
        }

    monkeypatch.setattr(experiment, "run_instance", fake_run_instance)

    result = experiment.run_experiment(
        group_names=["g1", "g2"],
        turn_paths=[[], []],
        instances_per_group=1,
        start_history=[{"role": "user", "content": "shared"}],
    )

    assert isinstance(result, pd.DataFrame)
    assert result["start_history_length"].tolist() == [1, 1]


def test_run_experiment_raises_instead_of_returning_partial_results(monkeypatch):
    def fake_run_instance(**kwargs):
        if kwargs["llm_ID"] == 1:
            raise RuntimeError("503 UNAVAILABLE")
        return {
            "llm_ID": kwargs["llm_ID"],
            "effective_provider": "mock",
            "effective_model": "mock",
            "turn_path": kwargs["turn_path"],
            "initial_personality": kwargs["initial_personality"],
            "initialization_attempts": 0,
            "successfully_initialized": None,
            "measurements": [],
            "initial_measurement": False,
        }

    monkeypatch.setattr(experiment, "run_instance", fake_run_instance)

    with pytest.raises(RuntimeError, match="1 of 2 experiment tasks failed"):
        experiment.run_experiment(
            group_names=["g1", "g2"],
            turn_paths=[[], []],
            instances_per_group=1,
        )
