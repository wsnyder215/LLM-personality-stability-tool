"""Regression tests for reusable personality PCA loading sets (no API calls)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from ai_in_loop.analysis import perform_pca_analysis
from ai_in_loop.pca_loadings import (
    PERSONALITY_TRAITS,
    apply_loading_set,
    fit_pca_loading_set,
    load_default_personality_loading_set,
    load_loading_set,
    save_loading_set,
)
from dataAnalysis.generate_pca_loadings import combine_trait_data


def _personality_frame() -> pd.DataFrame:
    """Return small, complete trait data with variation in every dimension."""
    values = np.array(
        [
            [4.0, 3.0, 2.0, 4.0, 2.0, 1.0, 3.0, 2.0],
            [3.0, 4.0, 4.0, 3.0, 3.0, 2.0, 2.0, 4.0],
            [2.0, 2.0, 3.0, 5.0, 4.0, 4.0, 1.0, 3.0],
            [5.0, 5.0, 5.0, 2.0, 1.0, 3.0, 5.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 5.0, 5.0, 4.0, 5.0],
            [4.0, 2.0, 5.0, 4.0, 3.0, 2.0, 1.0, 4.0],
        ]
    )
    return pd.DataFrame(values, columns=PERSONALITY_TRAITS)


def test_fitted_loading_set_matches_sklearn_transform():
    frame = _personality_frame()

    loading_set = fit_pca_loading_set(frame, name="test_set", n_components=3)
    expected = PCA(n_components=3).fit_transform(
        StandardScaler().fit_transform(frame.loc[:, PERSONALITY_TRAITS])
    )

    result = apply_loading_set(frame, loading_set)

    np.testing.assert_allclose(result.to_numpy(), expected)
    assert result.columns.tolist() == ["PC1", "PC2", "PC3"]


def test_loading_set_json_round_trip_preserves_projection(tmp_path):
    frame = _personality_frame()
    original = fit_pca_loading_set(frame, name="round_trip", n_components=0.95)

    path = save_loading_set(original, tmp_path / "round_trip.json")
    reloaded = load_loading_set(path)

    assert reloaded.name == "round_trip"
    assert reloaded.trait_columns == PERSONALITY_TRAITS
    pd.testing.assert_frame_equal(reloaded.transform(frame), original.transform(frame))


def test_default_loading_set_projects_synthetic_scores(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    loading_set = load_default_personality_loading_set()
    assert loading_set.name == "persona_pca_05"
    assert loading_set.trait_columns == PERSONALITY_TRAITS
    assert loading_set.component_columns == ["PC1", "PC2", "PC3", "PC4", "PC5"]

    # Fixed references from summing (score - mean) / scale * loading for
    # each trait in the shipped definition. Both raw rows are synthetic.
    frame = pd.DataFrame([[3] * 8, [4, 3, 2, 4, 2, 1, 3, 2]], columns=PERSONALITY_TRAITS)
    expected = [
        [-0.838602585756, 2.018402930626, -0.877194885543, -1.027297753528, 0.482434339986],
        [-2.695463941358, 0.512521676162, -0.562107326546, -0.749297020902, -1.243535608105],
    ]
    np.testing.assert_allclose(loading_set.transform(frame), expected, rtol=0, atol=1e-12)


def test_exploratory_pca_returns_fitted_model_coordinates_and_variance():
    frame = _personality_frame()
    pca, coordinates, variance = perform_pca_analysis(frame, list(PERSONALITY_TRAITS))
    expected = PCA(n_components=2).fit(StandardScaler().fit_transform(frame))
    np.testing.assert_allclose(pca.components_, expected.components_)
    np.testing.assert_allclose(coordinates, expected.transform(StandardScaler().fit_transform(frame)))
    np.testing.assert_allclose(variance, expected.explained_variance_ratio_)


def test_fitting_rejects_a_constant_trait_by_name():
    frame = _personality_frame()
    frame["Openness"] = 3.0
    with pytest.raises(ValueError, match="constant trait columns.*Openness"):
        fit_pca_loading_set(frame, name="constant_trait")


def test_loading_set_reports_missing_and_invalid_trait_values():
    frame = _personality_frame()
    loading_set = fit_pca_loading_set(frame, name="validation", n_components=2)

    with pytest.raises(KeyError, match="requires these trait columns"):
        loading_set.transform(frame.drop(columns="Openness"))

    invalid = frame.astype(object)
    invalid.loc[0, "Openness"] = "not a score"
    with pytest.raises(ValueError, match="missing or non-numeric"):
        loading_set.transform(invalid)


def test_combine_trait_data_aligns_supplemental_traits_by_keys():
    primary = pd.DataFrame(
        {
            "ID": [1, 2],
            "timestep": [0, 0],
            "Openness": [1.0, 2.0],
            "Conscientiousness": [1.0, 2.0],
            "Extraversion": [1.0, 2.0],
            "Agreeableness": [1.0, 2.0],
            "Neuroticism": [1.0, 2.0],
        }
    )
    # Deliberately reverse row order: score association must follow ID, not row.
    supplemental = pd.DataFrame(
        {
            "ID": [2, 1],
            "timestep": [0, 0],
            "Psychopathy": [20.0, 10.0],
            "Machiavellianism": [20.0, 10.0],
            "Narcissism": [20.0, 10.0],
        }
    )

    combined = combine_trait_data(primary, supplemental)

    assert combined["Psychopathy"].tolist() == [10.0, 20.0]
    assert set(PERSONALITY_TRAITS).issubset(combined.columns)


def test_nonfinite_projection_is_rejected_or_kept_as_an_explicit_gap():
    axes = load_default_personality_loading_set()
    frame = _personality_frame()
    frame.loc[0, "Openness"] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        axes.transform(frame)
    assert axes.transform(frame, allow_missing=True).iloc[0].isna().all()
