"""Optional refit against the original, externally supplied PCAStats inputs."""

import numpy as np
import pandas as pd
import pytest

from ai_in_loop.pca_loadings import fit_pca_loading_set, load_default_personality_loading_set
from dataAnalysis.generate_pca_loadings import combine_trait_data


def test_default_loading_set_reproduces_pcstats_pca_source_data(request):
    """The committed definition must remain reproducible from PCAStats inputs."""
    directory = request.config.getoption("--pca-source-dir")
    if directory is None:
        pytest.skip("Private PCAStats inputs required. Supply --pca-source-dir to reproduce the fit.")
    primary = pd.read_csv(directory / "05personaInit_pca_results.csv")
    supplemental = pd.read_csv(directory / "05personaInit_pca_results_sd3.csv")
    source_data = combine_trait_data(primary, supplemental)

    expected = fit_pca_loading_set(source_data, name="recomputed", n_components=0.95)
    actual = load_default_personality_loading_set()

    np.testing.assert_allclose(
        actual.loadings.to_numpy(), expected.loadings.to_numpy(), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        actual.transform(source_data).to_numpy(), expected.transform(source_data).to_numpy()
    )
