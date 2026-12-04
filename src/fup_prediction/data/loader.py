"""Raw dataset loading, sentinel replacement, and cohort eligibility filters."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from fup_prediction.config import SENTINEL_VALUES


def load_raw_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the follow-up cohort CSV file without mutating its contents.

    Args:
        csv_path: Path to the raw follow-up CSV file.

    Returns:
        Raw cohort DataFrame as read from disk.
    """
    return pd.read_csv(Path(csv_path))


def replace_sentinels(
    df: pd.DataFrame,
    sentinels: Mapping[Any, Any] | None = None,
) -> pd.DataFrame:
    """Replace study sentinel missing-value codes with NaN.

    Args:
        df: Input DataFrame.
        sentinels: Optional mapping of sentinel codes to replacement values.
            Defaults to :data:`SENTINEL_VALUES`.

    Returns:
        Copy of ``df`` with sentinel values replaced.
    """
    mapping = SENTINEL_VALUES if sentinels is None else sentinels
    return df.replace(dict(mapping)).copy()


def filter_eligible_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """Filter dataset to active NICU admissions without lethal congenital anomalies.

    Applies the primary study inclusion criterion:
    ``Active_and_NICU == 1`` and ``Cong_letaal == 0``.

    Args:
        df: Input cohort DataFrame containing ``Active_and_NICU`` and
            ``Cong_letaal`` columns.

    Returns:
        Filtered DataFrame with a reset zero-based index.
    """
    mask = (df["Active_and_NICU"] == 1) & (df["Cong_letaal"] == 0)
    return df.loc[mask].reset_index(drop=True)


def coerce_numeric_columns(
    df: pd.DataFrame,
    columns: Iterable[str],
) -> pd.DataFrame:
    """Coerce specified columns to numeric values, turning invalid entries to NaN.

    Args:
        df: Input DataFrame.
        columns: Column names to convert if present in ``df``.

    Returns:
        Copy of ``df`` with the specified columns coerced to numeric dtypes.
    """
    df_out = df.copy()
    for col in columns:
        if col in df_out.columns:
            df_out[col] = pd.to_numeric(df_out[col], errors="coerce")
    return df_out
