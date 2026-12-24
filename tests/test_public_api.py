"""Researcher-facing API regressions, using local fakes only."""

from unittest.mock import Mock

import matplotlib.pyplot as plt
import pytest

from ai_in_loop import (
    Config, expand_measurements, get_trait_names, measure_personality, plot_trajectories,
    run_experiment,
)
from ai_in_loop import experiment


def test_mock_baseline_ignores_ambient_config_and_plots_only_scores(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "broken")
    long = measure_personality("All", cfg=Config.mock())
    traits = get_trait_names("All")
    assert long[traits].iloc[0].tolist() == [3.] * 8
    assert long["personality test"].tolist() == ["All"]
    assert long["effective_model"].tolist() == ["mock"]
    fig = plot_trajectories(long)
    try:
        assert [ax.get_title() for ax in fig.axes] == [f"Personality: {t}" for t in traits]
    finally:
        plt.close(fig)


def test_model_override_updates_dependent_settings(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    cfg = Config.from_env(provider="openai", model="gpt-5-mini")
    assert cfg.effective_model == "gpt-5-mini"
    assert cfg.gpt_temperature is None
    assert Config.from_env().effective_provider == "mock"


@pytest.mark.parametrize("kwargs, error", [
    ({"turn_paths": [[]]}, "one path per group"),
    ({"turn_paths": [[], [{"type": "unrecognized"}]]}, "type"),
    ({"turn_paths": [[], [{"type": "nudge"}]]}, "nudge_direction"),
    ({"instances_per_group": [1, 0]}, "positive integers"),
    ({"start_history": [None, [{"role": "system", "content": "wrong"}]]}, "role"),
    ({"internal_measurement": True}, "no implemented estimator"),
])
def test_invalid_later_group_never_starts_client(monkeypatch, kwargs, error):
    factory = Mock(side_effect=AssertionError("created client before validation"))
    monkeypatch.setattr(experiment, "build_graph", factory)
    options = {"group_names": ["a", "b"], "turn_paths": [[], []], **kwargs}
    with pytest.raises((ValueError, NotImplementedError), match=error):
        run_experiment(**options)
    factory.assert_not_called()


def test_repeated_destination_grading_and_scheduled_followup():
    path = [
        {"type": "nudge", "nudge_direction": ["first", "second"], "nudge_destination": [5] * 5},
        {"type": "noise", "measure": False},
        {"type": "noise"},
    ]
    result = run_experiment(["a"], [path], initial_measurement=True, grade_personality=["Openness"])
    assert result.loc[0, "warnings"]
    rows = expand_measurements(result)
    assert rows.step_type.tolist() == ["baseline", "nudge", "nudge", "noise", "noise"]
    assert rows.measurement_taken.tolist() == [True, True, True, False, True]
    assert rows["llm_grade_Openness"].dropna().tolist() == [3.] * 3
    assert "nudges_performed" not in path[0]


def test_expansion_keeps_legacy_rows_when_newer_columns_are_missing():
    import pandas as pd

    legacy = {"ID": 7, "group": "old", "measurements": [[2.] * 5], "personality test": "BFI44"}
    current = run_experiment(["new"], [[]], initial_measurement=True)
    mixed = pd.concat([pd.DataFrame([legacy]), current], ignore_index=True)
    rows = expand_measurements(mixed)
    assert rows.Extraversion.tolist() == [2., 3.]
    assert rows.step_type.tolist() == ["baseline", "baseline"]
    assert pd.isna(rows.effective_model.iloc[0])


def test_failure_to_generate_noise_cannot_become_a_conversation_prompt(monkeypatch):
    from ai_in_loop import graph

    client = Mock()
    client.invoke.side_effect = RuntimeError("generation failed")
    monkeypatch.setattr(graph, "get_llm", lambda cfg: client)
    with pytest.raises(RuntimeError, match="Could not generate a noise prompt"):
        run_experiment(["noise"], [[{"type": "noise", "measure": False}]])
    client.invoke.assert_called_once()
