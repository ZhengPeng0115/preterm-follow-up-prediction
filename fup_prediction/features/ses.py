"""Dutch SCP Socio-Economic Status (SES) lookup by postal code and admission year."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fup_prediction.config import (
    DEFAULT_PATH_CONFIG,
    DEFAULT_POSTAL_CODE_MODE,
    POSTAL_CODE_SENTINEL_CODES,
    STATUS_SCORE_COLUMNS,
)


def _assign_status_edition(year_admission: pd.Series) -> np.ndarray:
    """Map admission year to the corresponding Dutch SCP status score edition."""
    conditions = [
        year_admission <= 2009,
        year_admission.between(2010, 2013, inclusive="both"),
        year_admission.between(2014, 2015, inclusive="both"),
        year_admission == 2016,
    ]
    choices = [
        "statusscore06",
        "statusscore10",
        "statusscore14",
        "statusscore16",
    ]
    return np.select(conditions, choices, default="statusscore17")


def lookup_ses(
    df: pd.DataFrame,
    statusscores_path: str | Path = DEFAULT_PATH_CONFIG.statusscores_csv,
) -> pd.Series:
    """Look up Socio-Economic Status (SES) scores by admission year and postal code.

    Missing or sentinel postal codes (``999``, ``9999``) are filled with the
    cohort mode of valid postal codes (falling back to ``5213`` if none are
    valid). Postal codes without a matching SCP entry are filled with the
    cohort median matched score.

    Args:
        df: DataFrame containing ``Year_admission`` and ``Postal_code`` columns.
        statusscores_path: Path to the SCP ``statusscores.csv`` reference table.

    Returns:
        Series of SES scores aligned with ``df.index``.
    """
    df_temp = df[["Year_admission", "Postal_code"]].copy()
    valid_pc = pd.to_numeric(df_temp["Postal_code"], errors="coerce")
    valid_pc = valid_pc.mask(valid_pc.isin(POSTAL_CODE_SENTINEL_CODES))
    mode_series = valid_pc.mode()
    mode_pc = (
        int(mode_series.iloc[0])
        if not mode_series.empty
        else DEFAULT_POSTAL_CODE_MODE
    )
    df_temp["Postal_code"] = valid_pc.fillna(mode_pc).astype(int)

    df_ses = pd.read_csv(
        Path(statusscores_path),
        usecols=["pcnr", *STATUS_SCORE_COLUMNS],
    )
    df_ses["pcnr"] = df_ses["pcnr"].astype(int)

    df_temp["edition"] = _assign_status_edition(df_temp["Year_admission"])
    status_long = df_ses.melt(
        id_vars="pcnr",
        value_vars=list(STATUS_SCORE_COLUMNS),
        var_name="edition",
        value_name="score",
    )

    merged = df_temp.merge(
        status_long,
        how="left",
        left_on=["Postal_code", "edition"],
        right_on=["pcnr", "edition"],
    )
    median_score = merged["score"].dropna().median()
    merged["score"] = merged["score"].fillna(median_score)
    merged.index = df.index
    return merged["score"]
