"""Domain-specific feature engineering and feature-set assembly helpers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from fup_prediction.config import (
    DEFAULT_PATH_CONFIG,
    EXCLUDED_COLUMN_PATTERN,
    FEATURES_TO_REMOVE,
    FOLLOWUP_COLUMN_PATTERN,
    INTERMEDIATE_FEATURE_TOKENS,
)
from fup_prediction.features.ses import lookup_ses


def engineer_features(
    df: pd.DataFrame,
    statusscores_path: str | Path = DEFAULT_PATH_CONFIG.statusscores_csv,
    features_to_remove: Sequence[str] = FEATURES_TO_REMOVE,
    drop_excluded_columns: bool = True,
) -> pd.DataFrame:
    """Create domain-specific engineered features without mutating ``df``.

    Adds ``Age_Mother_Parity``, ``VentilationperGA``, ``Pedu_effect``, and
    ``SES`` in that exact order, drops redundant raw columns, and optionally
    removes identifier, mortality, and eligibility indicator columns.

    Args:
        df: Cleaned cohort DataFrame.
        statusscores_path: Path to the SCP ``statusscores.csv`` file.
        features_to_remove: Redundant raw columns to drop after engineering.
        drop_excluded_columns: Whether to remove columns matching
            :data:`EXCLUDED_COLUMN_PATTERN`.

    Returns:
        Engineered DataFrame ready for timepoint extraction.
    """
    df_out = df.copy()
    df_out["Age_Mother_Parity"] = df["Age_Mother"] * (df["Pariteit"] + 1)
    df_out["VentilationperGA"] = df["Ventilation_days"] / df["GA"]
    df_out["Pedu_effect"] = df["Opleiding_M_LNR"] + df["Opleiding_P_LNR"]
    df_out["SES"] = lookup_ses(
        df[["Year_admission", "Postal_code"]],
        statusscores_path=statusscores_path,
    )
    df_out = df_out.drop(columns=list(features_to_remove))

    if drop_excluded_columns:
        keep_mask = ~df_out.columns.str.contains(EXCLUDED_COLUMN_PATTERN)
        df_out = df_out.loc[:, keep_mask]

    return df_out


def get_full_clinical_features(df_ready: pd.DataFrame) -> list[str]:
    """Return ordered baseline clinical feature columns excluding follow-up cols.

    Args:
        df_ready: Engineered cohort DataFrame.

    Returns:
        List of clinical feature column names preserving original column order.
    """
    clinical_mask = ~df_ready.columns.str.contains(FOLLOWUP_COLUMN_PATTERN)
    return df_ready.columns[clinical_mask].to_list()


def assemble_feature_list(
    base_features: Sequence[str],
    extra_features: Sequence[str] | None = None,
) -> list[str]:
    """Combine intermediate follow-up features with base clinical features.

    Preserves the exact ordering convention where ``extra_features`` precede
    ``base_features``.

    Args:
        base_features: Baseline clinical feature names.
        extra_features: Optional intermediate follow-up feature names.

    Returns:
        New list of feature names.
    """
    base_list = list(base_features)
    if extra_features:
        return list(extra_features) + base_list
    return base_list


def has_intermediate_features(features: Sequence[str]) -> bool:
    """Check whether any feature name corresponds to an intermediate follow-up."""
    return any(
        token in feature
        for feature in features
        for token in INTERMEDIATE_FEATURE_TOKENS
    )
