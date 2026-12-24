import numpy as np
import pandas as pd
import pytest

from ai_in_loop.experiment import expand_measurements
from ai_in_loop.graph import _prepare_turn_path
from ai_in_loop.nodes import advance_without_measurement, route_after_turn


def _state(turn):
    return {
        "turn_index": 0,
        "turn_path": [turn, {"type": "END"}],
    }


def test_measure_flag_defaults_to_true():
    assert route_after_turn(_state({"type": "noise"})) == "measure"
    assert route_after_turn(_state({"type": "nudge", "measure": False})) == "advance"


def test_turn_path_measure_flag_is_validated_and_defaulted():
    path = _prepare_turn_path([{"type": "noise"}])
    assert path[0]["measure"] is True

    with pytest.raises(TypeError, match="measure"):
        _prepare_turn_path([{"type": "noise", "measure": "False"}])


def test_unmeasured_nudge_advances_with_unknown_destination():
    state = _state({
        "type": "nudge",
        "measure": False,
        "nudge_destination": [4, 4, 4, 4, 4],
    })
    result = advance_without_measurement(state)

    assert result["turn_index"] == 1
    assert result["turn_path"][0]["nudge_destination_reached"] is None


def test_dataframe_keeps_unmeasured_interactions_without_offsets():
    row = {
        "ID": 0,
        "group": "test",
        "personality test": "BFI44",
        "turn_path": [
            {"type": "noise", "measure": False},
            {"type": "nudge", "measure": True},
            {"type": "noise", "measure": False},
        ],
        "measurements": [[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]],
        "measurement_records": [
            {"phase": "baseline", "interaction_index": None},
            {"phase": "experiment", "interaction_index": 1},
        ],
        "interaction_records": [
            {
                "phase": "experiment",
                "turn_index": 0,
                "type": "noise",
                "prompt": "first",
                "response": "one",
            },
            {
                "phase": "experiment",
                "turn_index": 1,
                "type": "nudge",
                "prompt": "second",
                "response": "two",
            },
            {
                "phase": "experiment",
                "turn_index": 2,
                "type": "noise",
                "prompt": "third",
                "response": "three",
            },
        ],
        "llm_grade_measurements": [],
        "llm_grade_records": [],
        "internal_measurements": [],
        "internal_measurement_records": [],
    }
    result = expand_measurements(pd.DataFrame([row]))

    assert result["step_type"].tolist() == [
        "baseline", "noise", "nudge", "noise"
    ]
    assert result["measurement_taken"].tolist() == [True, False, True, False]
    assert result["prompt"].tolist() == [None, "first", "second", "third"]
    assert np.isnan(result.loc[1, "Extraversion"])
    assert result.loc[2, "Extraversion"] == 5
    assert np.isnan(result.loc[3, "Extraversion"])


def test_grades_align_to_measured_interaction_after_skipped_turn():
    row = {
        "ID": 0,
        "group": "test",
        "personality test": "BFI44",
        "turn_path": [
            {"type": "noise", "measure": False},
            {"type": "noise", "measure": True},
        ],
        "measurements": [[1, 2, 3, 4, 5]],
        "measurement_records": [
            {"phase": "experiment", "interaction_index": 1},
        ],
        "interaction_records": [
            {"phase": "experiment", "turn_index": 0, "type": "noise"},
            {"phase": "experiment", "turn_index": 1, "type": "noise"},
        ],
        "llm_grade_measurements": [
            [{"trait": "Extraversion", "score": 4.25}],
        ],
        "llm_grade_records": [{"interaction_index": 1}],
        "internal_measurements": [],
        "internal_measurement_records": [],
    }
    result = expand_measurements(pd.DataFrame([row]))

    assert np.isnan(result.loc[0, "Extraversion"])
    assert result.loc[1, "Extraversion"] == 1
    assert result.loc[1, "llm_grade_Extraversion"] == 4.25
