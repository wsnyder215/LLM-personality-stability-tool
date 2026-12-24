import pandas as pd
import pytest

from ai_in_loop.experiment import expand_measurements
from ai_in_loop.graph import _prepare_start_history


def _wide_row(**overrides):
    row = {
        "ID": 0,
        "group": "test",
        "turn_path": [],
        "personality test": "BFI44",
        "measurements": [[1, 2, 3, 4, 5]],
        "measurement_records": [],
        "llm_grade_measurements": [],
        "llm_grade_records": [],
        "internal_measurements": [],
        "internal_measurement_records": [],
        "message_history": [],
        "state_responses": [],
        "start_history_length": 0,
        "interaction_records": [],
        "has_baseline": False,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_start_history_is_not_exported_as_experimental_prompt():
    start_history = [
        {"role": "user", "content": "old prompt"},
        {"role": "assistant", "content": "old response"},
    ]
    interaction = {
        "phase": "experiment",
        "turn_index": 0,
        "type": "nudge",
        "prompt": "new prompt",
        "response": "new response",
    }
    result = expand_measurements(_wide_row(
        turn_path=[{"type": "nudge", "nudge_direction": "new prompt"}],
        message_history=start_history + [
            {"role": "user", "content": "new prompt"},
            {"role": "assistant", "content": "new response"},
        ],
        start_history_length=2,
        interaction_records=[interaction],
        measurement_records=[{"phase": "experiment", "interaction_index": 0}],
    ))

    assert result.loc[0, "prompt"] == "new prompt"
    assert result.loc[0, "response"] == "new response"


def test_multiple_initialization_measurements_remain_baselines():
    result = expand_measurements(_wide_row(
        measurements=[[1] * 5, [2] * 5, [3] * 5],
        measurement_records=[
            {"phase": "baseline", "interaction_index": None},
            {"phase": "baseline", "interaction_index": None},
            {"phase": "experiment", "interaction_index": 0},
        ],
        interaction_records=[{
            "phase": "experiment",
            "turn_index": 0,
            "type": "noise",
            "prompt": "continue",
            "response": "okay",
        }],
        has_baseline=True,
    ))

    assert result["step_type"].tolist() == ["baseline", "baseline", "noise"]
    assert result["prompt"].tolist()[:2] == [None, None]
    assert result.loc[2, "prompt"] == "continue"


def test_grades_align_without_a_baseline():
    result = expand_measurements(_wide_row(
        llm_grade_measurements=[[{"trait": "Extraversion", "score": 4.5}]],
        interaction_records=[{
            "phase": "experiment",
            "turn_index": 0,
            "type": "noise",
            "prompt": "hello",
            "response": "hi",
        }],
        measurement_records=[{"phase": "experiment", "interaction_index": 0}],
    ))

    assert result.loc[0, "llm_grade_Extraversion"] == 4.5


def test_start_history_is_validated_and_copied():
    history = [{"role": "user", "content": "hello"}]
    prepared = _prepare_start_history(history)
    history[0]["content"] = "changed"

    assert prepared == [{"role": "user", "content": "hello"}]
    with pytest.raises(ValueError, match="role"):
        _prepare_start_history([{"role": "system", "content": "unsupported"}])
