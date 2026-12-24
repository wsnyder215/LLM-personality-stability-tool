"""Reusable, named PCA loading sets for personality-data analyses.

The PCA axes used in this project must be fitted once and then applied with
the *same* trait order, centering means, and scaling factors.  This module
keeps those operations together so analyses can select a named loading-set
JSON file instead of copying coefficients into notebooks.

Most analysis code should use :func:`load_loading_set` followed by
:func:`apply_loading_set`.  To make a new set of axes from compatible data,
use :func:`fit_pca_loading_set` (or the ``dataAnalysis/generate_pca_loadings.py``
command) and save the result with :func:`save_loading_set`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import dataAnalysis

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# This explicit order is the order used when the original five-component
# personality projection was fitted in PCAStats.ipynb.  Changing it changes
# how a loading vector is interpreted, so do not reorder it casually.
PERSONALITY_TRAITS: tuple[str, ...] = (
    "Openness",
    "Conscientiousness",
    "Extraversion",
    "Agreeableness",
    "Neuroticism",
    "Psychopathy",
    "Machiavellianism",
    "Narcissism",
)


@dataclass(frozen=True)
class PCALoadingSet:
    """A PCA projection plus the scaling information needed to reuse it.

    Parameters are intentionally stored by trait name, while
    ``trait_columns`` preserves their required order.  Use ``transform`` to
    turn compatible raw trait columns into comparable PC coordinates.
    """

    name: str
    trait_columns: tuple[str, ...]
    means: Mapping[str, float]
    scales: Mapping[str, float]
    loadings: pd.DataFrame
    explained_variance_ratio: Mapping[str, float] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the definition early, before it is used in an analysis."""
        traits = list(self.trait_columns)
        if not self.name:
            raise ValueError("A PCA loading set must have a non-empty name.")
        if not traits or len(set(traits)) != len(traits):
            raise ValueError("trait_columns must be a non-empty list of unique names.")

        expected = set(traits)
        if set(self.means) != expected or set(self.scales) != expected:
            raise ValueError("means and scales must each define exactly trait_columns.")
        if list(self.loadings.index) != traits:
            raise ValueError("loadings index must match trait_columns in the same order.")
        if self.loadings.empty or self.loadings.columns.duplicated().any():
            raise ValueError("loadings must contain one or more uniquely named components.")

        for trait in traits:
            mean, scale = float(self.means[trait]), float(self.scales[trait])
            if not np.isfinite(mean) or not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid mean or positive scale for trait {trait!r}.")
        if not np.isfinite(self.loadings.to_numpy(dtype=float)).all():
            raise ValueError("loadings must contain only finite numeric values.")

    @property
    def component_columns(self) -> list[str]:
        """Return PC column names in their fitted order (for example, PC1–PC5)."""
        return list(self.loadings.columns)

    def transform(
        self,
        frame: pd.DataFrame,
        components: Iterable[str] | None = None,
        *,
        allow_missing: bool = False,
    ) -> pd.DataFrame:
        """Project raw trait measurements in ``frame`` into this set's PCs.

        By default, missing or non-numeric trait values raise a clear error.
        Pass ``allow_missing=True`` to retain them as all-``NaN`` PC rows,
        which can be useful when an analysis intentionally handles gaps later.
        """
        missing_columns = [trait for trait in self.trait_columns if trait not in frame]
        if missing_columns:
            raise KeyError(
                f"{self.name!r} requires these trait columns: {missing_columns}"
            )

        component_columns = (
            self.component_columns if components is None else list(components)
        )
        unknown_components = set(component_columns) - set(self.component_columns)
        if unknown_components:
            raise KeyError(
                f"{self.name!r} does not define components: {sorted(unknown_components)}"
            )
        if not component_columns:
            raise ValueError("At least one PCA component must be selected.")

        raw = frame.loc[:, self.trait_columns].apply(pd.to_numeric, errors="coerce")
        raw = raw.replace([np.inf, -np.inf], np.nan)
        invalid = raw.isna().any(axis=1)
        if invalid.any() and not allow_missing:
            examples = raw.index[invalid].tolist()[:5]
            raise ValueError(
                f"{self.name!r} cannot project rows with missing or non-numeric "
                f"trait values (including non-finite values). Example row indexes: {examples}"
            )

        means = pd.Series(self.means, index=self.trait_columns, dtype=float)
        scales = pd.Series(self.scales, index=self.trait_columns, dtype=float)
        standardized = raw.subtract(means, axis="columns").divide(scales, axis="columns")
        return standardized.dot(self.loadings.loc[:, component_columns])

    def to_dict(self) -> dict[str, Any]:
        """Serialize this set into the documented, portable JSON structure."""
        return {
            "name": self.name,
            "trait_columns": list(self.trait_columns),
            "scaler": {
                "method": "StandardScaler",
                "means": {trait: float(self.means[trait]) for trait in self.trait_columns},
                "scales": {trait: float(self.scales[trait]) for trait in self.trait_columns},
            },
            "pca": {
                "loadings": {
                    component: {
                        trait: float(self.loadings.loc[trait, component])
                        for trait in self.trait_columns
                    }
                    for component in self.component_columns
                },
                "explained_variance_ratio": {
                    component: float(self.explained_variance_ratio[component])
                    for component in self.component_columns
                    if component in self.explained_variance_ratio
                },
            },
            "metadata": dict(self.metadata),
        }


def fit_pca_loading_set(
    frame: pd.DataFrame,
    trait_columns: Sequence[str] = PERSONALITY_TRAITS,
    *,
    name: str,
    n_components: int | float = 0.95,
    metadata: Mapping[str, Any] | None = None,
) -> PCALoadingSet:
    """Fit PCA to raw trait columns and return a reusable loading definition.

    ``n_components`` accepts an integer number of PCs or a float in ``(0, 1)``
    representing the desired explained-variance proportion.  The exact
    population-standard-deviation scaling used by ``StandardScaler`` is saved
    with the PCA axes, so applying the returned set reproduces PCA.transform.
    """
    trait_columns = tuple(trait_columns)
    missing_columns = [trait for trait in trait_columns if trait not in frame]
    if missing_columns:
        raise KeyError(f"Cannot fit PCA; missing trait columns: {missing_columns}")
    if len(set(trait_columns)) != len(trait_columns):
        raise ValueError("trait_columns must contain unique names.")

    values = frame.loc[:, trait_columns].apply(pd.to_numeric, errors="coerce")
    invalid = values.isna().any(axis=1)
    if invalid.any():
        examples = values.index[invalid].tolist()[:5]
        raise ValueError(
            "Cannot fit PCA with missing or non-numeric trait values. "
            f"Example row indexes: {examples}"
        )
    if len(values) < 2:
        raise ValueError("At least two complete rows are needed to fit PCA.")

    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(values)
    zero_variance = [
        trait for trait, variance in zip(trait_columns, scaler.var_) if variance == 0
    ]
    if zero_variance:
        raise ValueError(f"Cannot fit PCA with constant trait columns: {zero_variance}")

    pca = PCA(n_components=n_components)
    pca.fit(scaled_values)
    component_columns = [f"PC{i + 1}" for i in range(pca.n_components_)]
    loadings = pd.DataFrame(
        pca.components_.T, index=trait_columns, columns=component_columns, dtype=float
    )
    explained_variance_ratio = dict(zip(component_columns, pca.explained_variance_ratio_))

    return PCALoadingSet(
        name=name,
        trait_columns=trait_columns,
        means=dict(zip(trait_columns, scaler.mean_)),
        scales=dict(zip(trait_columns, scaler.scale_)),
        loadings=loadings,
        explained_variance_ratio=explained_variance_ratio,
        metadata={
            "n_observations": int(len(values)),
            "n_components_requested": n_components,
            **(dict(metadata) if metadata else {}),
        },
    )


def save_loading_set(loading_set: PCALoadingSet, path: str | Path) -> Path:
    """Save a loading set as readable JSON and return the destination path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(loading_set.to_dict(), indent=2) + "\n", encoding="utf-8")
    return path


def load_loading_set(path: str | Path) -> PCALoadingSet:
    """Load a JSON definition created by :func:`save_loading_set`."""
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"PCA loading-set file was not found: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"PCA loading-set file is not valid JSON: {path}") from error

    try:
        trait_columns = tuple(payload["trait_columns"])
        scaler = payload["scaler"]
        pca = payload["pca"]
        loading_values = pca["loadings"]
        loadings = pd.DataFrame(loading_values).reindex(trait_columns)
        return PCALoadingSet(
            name=str(payload["name"]),
            trait_columns=trait_columns,
            means=scaler["means"],
            scales=scaler["scales"],
            loadings=loadings,
            explained_variance_ratio=pca.get("explained_variance_ratio", {}),
            metadata=payload.get("metadata", {}),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid PCA loading-set structure in {path}: {error}") from error


def default_personality_loading_path() -> Path:
    """Return the repository's PCA set fitted from the PCAStats dataset."""
    return project_loading_directory() / "persona_pca_05.json"


def project_loading_directory() -> Path:
    """Return the installed package directory containing named loading-set JSON files."""
    return Path(dataAnalysis.__file__).resolve().parent / "pca_loadings"


def load_project_loading_set(name: str = "persona_pca_05") -> PCALoadingSet:
    """Load a named project loading set from ``dataAnalysis/pca_loadings``.

    Analyses should expose ``PCA_LOADING_SET_NAME`` as a user setting and pass
    it here.  For example, setting it to ``"my_follow_up_pca"`` selects
    ``dataAnalysis/pca_loadings/my_follow_up_pca.json`` without copying any
    coefficients or scaling values into the analysis.
    """
    if not name or Path(name).name != name or name.endswith(".json"):
        raise ValueError(
            "Loading-set name must be a bare name without '.json' or path separators."
        )
    return load_loading_set(project_loading_directory() / f"{name}.json")


def load_default_personality_loading_set() -> PCALoadingSet:
    """Load the fixed PCAStats projection used for the project's PC analyses."""
    return load_project_loading_set()


def apply_loading_set(
    frame: pd.DataFrame,
    loading_set: PCALoadingSet,
    components: Iterable[str] | None = None,
    *,
    allow_missing: bool = False,
) -> pd.DataFrame:
    """Convenience wrapper for ``loading_set.transform(frame, ...)``.

    It makes analysis cells concise while leaving the named loading definition
    visible at the call site.
    """
    return loading_set.transform(
        frame, components=components, allow_missing=allow_missing
    )
