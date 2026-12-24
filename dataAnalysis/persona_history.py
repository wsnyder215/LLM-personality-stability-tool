"""Utilities for restoring persona message history to analysis dataframes."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterable

import pandas as pd


DEFAULT_HISTORY_COLUMNS = (
    "message_history",
    "start_history_length",
    "persona_index",
    "persona_name",
    "persona_description",
)


def _available_columns(df: pd.DataFrame, columns: Iterable[str]) -> list[str]:
    return [column for column in columns if column in df.columns]


def _require_columns(df: pd.DataFrame, columns: Iterable[str], frame_name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{frame_name} is missing required columns: {missing}")


def _describe_duplicate_keys(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return (
        df.loc[df.duplicated(keys, keep=False), keys]
        .value_counts()
        .rename("count")
        .reset_index()
        .head(10)
    )


def add_message_history(
    df: pd.DataFrame,
    history_source: pd.DataFrame,
    keys: Iterable[str] = ("ID", "group"),
    history_columns: Iterable[str] = DEFAULT_HISTORY_COLUMNS,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Attach persona history columns to an analysis dataframe.

    The merge is validated as many-to-one: every row in ``df`` must match
    exactly one row in ``history_source`` by ``keys``. This allows long data
    with multiple timesteps per persona, while preventing ambiguous history
    assignment from duplicate source keys.
    """
    keys = list(keys)
    _require_columns(df, keys, "df")
    _require_columns(history_source, keys, "history_source")

    columns_to_merge = _available_columns(history_source, history_columns)
    if "message_history" not in columns_to_merge:
        raise ValueError("history_source must contain a message_history column")

    duplicate_source_keys = history_source.duplicated(keys, keep=False)
    if duplicate_source_keys.any():
        examples = _describe_duplicate_keys(history_source, keys)
        raise ValueError(
            "history_source has duplicate merge keys, so histories would be "
            f"ambiguous. Example duplicates:\n{examples.to_string(index=False)}"
        )

    existing_history_columns = [column for column in columns_to_merge if column in df.columns]
    if existing_history_columns and not overwrite:
        raise ValueError(
            "df already contains history columns. Pass overwrite=True to replace: "
            f"{existing_history_columns}"
        )

    result = df.copy()
    if existing_history_columns:
        result = result.drop(columns=existing_history_columns)

    source_subset = history_source[keys + columns_to_merge].copy()
    merged = result.merge(
        source_subset,
        on=keys,
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    unmatched = merged["_merge"].ne("both")
    if unmatched.any():
        examples = merged.loc[unmatched, keys].drop_duplicates().head(10)
        raise ValueError(
            "Some rows did not match any history_source row. Example keys:\n"
            f"{examples.to_string(index=False)}"
        )

    return merged.drop(columns="_merge")


def default_history_source_path(data_path: str | Path) -> Path:
    """Infer the wide/raw CSV path that should contain message history."""
    path = Path(data_path)
    name = path.name
    for suffix in ("_long.csv", "_expanded.csv"):
        if name.endswith(suffix):
            return path.with_name(name.removesuffix(suffix) + "_wide.csv")
    raise ValueError(
        "Cannot infer history source path. Pass history_source_path explicitly "
        "or use a filename ending in _long.csv or _expanded.csv."
    )


def load_measurement_df_with_history(
    data_path: str | Path,
    history_source_path: str | Path | None = None,
    keys: Iterable[str] = ("ID", "group"),
) -> pd.DataFrame:
    """Load a long/expanded CSV and restore history from its matching wide CSV."""
    data_path = Path(data_path)
    if history_source_path is None:
        history_source_path = default_history_source_path(data_path)

    df = pd.read_csv(data_path)
    history_source = pd.read_csv(history_source_path)
    return add_message_history(df, history_source, keys=keys)


def parse_message_history(value: object) -> list[dict]:
    """Convert a CSV-loaded message_history string back to a list of dicts."""
    if isinstance(value, list):
        return value
    if pd.isna(value):
        return []
    if not isinstance(value, str):
        raise TypeError(f"message_history must be a string or list, got {type(value)}")

    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        raise ValueError("message_history did not parse to a list")
    for index, message in enumerate(parsed):
        if not isinstance(message, dict):
            raise ValueError(f"message_history[{index}] is not a dict")
        if message.get("role") not in {"user", "assistant"}:
            raise ValueError(f"message_history[{index}] has invalid role")
        if not isinstance(message.get("content"), str):
            raise ValueError(f"message_history[{index}] has non-string content")
    return parsed


def parse_message_history_column(
    df: pd.DataFrame,
    column: str = "message_history",
) -> pd.DataFrame:
    """Return a copy with ``column`` parsed into Python lists."""
    _require_columns(df, [column], "df")
    result = df.copy()
    result[column] = result[column].map(parse_message_history)
    return result
