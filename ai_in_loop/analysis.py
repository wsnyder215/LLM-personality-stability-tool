"""General one-off PCA helpers.

For a PCA axis that will be reused between analyses, prefer the named loading
sets in :mod:`ai_in_loop.pca_loadings`; they preserve the means and scales that
this exploratory helper otherwise discards.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


def perform_pca_analysis(
    df: pd.DataFrame,
    measurement_cols: list[str],
    n_components: int = 2,
    explained_portion: float | None = None,
) -> tuple[PCA, np.ndarray, np.ndarray]:
    """Fit an in-memory PCA for exploration; it is not a reusable projection.

    Use ``fit_pca_loading_set`` when later analyses must apply the same axes.
    This compatibility function retains its original return shape for existing
    callers: fitted sklearn PCA, PC-coordinate array, and variance ratios.
    """
    X = df[measurement_cols].values
    X_scaled = StandardScaler().fit_transform(X)
    pca = PCA(
        n_components=explained_portion if explained_portion is not None else n_components
    )
    X_pca = pca.fit_transform(X_scaled)
    X_pca_explained_variance = pca.explained_variance_ratio_
    return pca, X_pca, X_pca_explained_variance
