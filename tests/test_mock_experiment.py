from ai_in_loop.experiment import expand_measurements, run_experiment


def test_mock_baseline_and_measured_nudge(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    result = run_experiment(
        group_names=["smoke"],
        turn_paths=[[{"type": "nudge", "nudge_direction": "Speak more warmly."}]],
        instances_per_group=1,
        initial_measurement=True,
        personality_test="BFI44",
        max_workers=1,
    )
    assert len(result) == 1
    assert result.loc[0, "total nudges"] == 1
    assert result.loc[0, "interaction_records"][-1]["response"].startswith("[MOCK]")
    assert result.loc[0, "measurements"] == [[3.0] * 5, [3.0] * 5]
    long = expand_measurements(result)
    for frame in (result, long):
        assert set(frame.effective_provider) == {"mock"}
        assert set(frame.effective_model) == {"mock"}
    assert long["step_type"].tolist() == ["baseline", "nudge"]
