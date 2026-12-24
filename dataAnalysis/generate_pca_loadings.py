"""Create a reusable PCA loading-set JSON file from personality measurements.

This command is the reproducible replacement for the PCA fitting cell in
``PCAStats.ipynb``.  Give it a CSV with the eight named personality traits and
it saves both the PCA loadings and the exact StandardScaler statistics needed
to apply them later.

The original PCAStats source stores BFI and SD-3 trait scores in separate CSVs.
For that layout, pass the BFI file first and the SD-3 file via
``--supplemental-data``.  For a combined CSV, omit that option.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd


# Running ``python dataAnalysis/generate_pca_loadings.py`` starts Python in the
# dataAnalysis directory, so add the repository root before importing the
# reusable implementation.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__ and str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_in_loop.pca_loadings import (  # noqa: E402
    PERSONALITY_TRAITS,
    fit_pca_loading_set,
    save_loading_set,
)


def combine_trait_data(
    primary: pd.DataFrame,
    supplemental: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add traits missing from ``primary`` using a compatible secondary CSV.

    Rows are joined by ``ID`` and ``timestep`` when both files supply those
    columns.  This prevents the accidental row-position alignment used in the
    original notebook.  The returned dataframe retains every primary column.
    """
    if supplemental is None:
        return primary.copy()

    missing_traits = [trait for trait in PERSONALITY_TRAITS if trait not in primary]
    available_traits = [trait for trait in missing_traits if trait in supplemental]
    unavailable_traits = sorted(set(missing_traits) - set(available_traits))
    if unavailable_traits:
        raise KeyError(
            "The supplemental CSV does not provide primary's missing PCA "
            f"traits: {unavailable_traits}"
        )

    keys = [key for key in ("ID", "timestep") if key in primary and key in supplemental]
    if not keys:
        raise KeyError(
            "Primary and supplemental CSVs must share ID and/or timestep so "
            "their trait scores can be aligned safely."
        )
    if primary.duplicated(keys).any() or supplemental.duplicated(keys).any():
        raise ValueError(
            f"Primary and supplemental CSVs must be unique by merge keys {keys}."
        )

    supplemental_traits = supplemental.loc[:, [*keys, *available_traits]]
    combined = primary.merge(
        supplemental_traits, on=keys, how="left", validate="one_to_one"
    )
    if combined[available_traits].isna().any().any():
        raise ValueError("Some primary rows had no matching supplemental trait scores.")
    return combined


def parse_args() -> argparse.Namespace:
    """Parse the small, documented command-line interface for fitting PCA."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="CSV containing personality measurements.")
    parser.add_argument("output", type=Path, help="Destination JSON loading-set file.")
    parser.add_argument(
        "--name", default="personality_pca", help="Stable name stored inside the loading set."
    )
    parser.add_argument(
        "--variance-threshold",
        type=float,
        default=0.95,
        help="Fraction of variance to retain (default: 0.95).",
    )
    parser.add_argument(
        "--n-components",
        type=int,
        help="Use an exact number of components instead of --variance-threshold.",
    )
    parser.add_argument(
        "--supplemental-data",
        type=Path,
        help="Optional CSV providing trait columns absent from the primary CSV.",
    )
    return parser.parse_args()


def main() -> None:
    """Fit PCA from CLI inputs and report the reusable file that was written."""
    args = parse_args()
    if args.n_components is not None and not args.n_components > 0:
        raise ValueError("--n-components must be a positive integer.")
    if args.n_components is None and not 0 < args.variance_threshold < 1:
        raise ValueError("--variance-threshold must be strictly between 0 and 1.")

    primary = pd.read_csv(args.data)
    supplemental = pd.read_csv(args.supplemental_data) if args.supplemental_data else None
    frame = combine_trait_data(primary, supplemental)
    n_components = args.n_components or args.variance_threshold
    loading_set = fit_pca_loading_set(
        frame,
        name=args.name,
        n_components=n_components,
        metadata={
            "source_data": str(args.data),
            "supplemental_data": str(args.supplemental_data) if args.supplemental_data else None,
            "fitted_by": "dataAnalysis/generate_pca_loadings.py",
        },
    )
    output_path = save_loading_set(loading_set, args.output)
    retained_variance = sum(loading_set.explained_variance_ratio.values())
    print(
        f"Saved {loading_set.name!r} with {len(loading_set.component_columns)} PCs "
        f"({retained_variance:.4%} explained variance) to {output_path}"
    )


if __name__ == "__main__":
    main()
