"""Timepoint cohort filtering and binary neurodevelopmental target construction."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from fup_prediction.config import TimepointConfig


def compute_complete_followup_mask(
    df: pd.DataFrame,
    timepoint: TimepointConfig,
) -> pd.Series:
    """Compute boolean mask for subjects with complete 4-domain follow-up.

    A subject has complete follow-up at ``timepoint`` when all four outcome
    domains (neurology, vision, hearing, and cognitive score) are numeric
    and strictly below ``timepoint.valid_upper_bound``.

    Args:
        df: Cohort DataFrame containing follow-up domain columns.
        timepoint: Timepoint specification.

    Returns:
        Boolean Series aligned with ``df.index``.
    """
    mask = pd.Series(True, index=df.index, dtype=bool)
    for col in timepoint.domain_columns.values():
        numeric_vals = pd.to_numeric(df[col], errors="coerce")
        mask &= numeric_vals < timepoint.valid_upper_bound
    return mask


def prepare_timepoint_dataset(
    df_ready: pd.DataFrame,
    feature_cols: Sequence[str],
    tasks: Sequence[str],
    timepoint: TimepointConfig,
) -> pd.DataFrame:
    """Filter cohort to a follow-up timepoint and construct binary outcomes.

    Constructs binary impairment indicators for neurology, vision, hearing,
    cognitive outcome, and composite Neurodevelopmental Impairment (``ndi``).

    Args:
        df_ready: Engineered cohort DataFrame.
        feature_cols: Ordered feature column names to retain.
        tasks: Target task column names to include in the returned DataFrame.
        timepoint: Follow-up timepoint definition.

    Returns:
        DataFrame with ``feature_cols`` followed by ``tasks`` and reset index.
    """
    df = df_ready.copy()
    mask = compute_complete_followup_mask(df, timepoint)
    df = df.loc[mask].copy()

    domain_cols = ["neurology", "vision", "hearing", "cognitive"]

    for domain in ("neurology", "vision", "hearing"):
        raw_col = timepoint.domain_columns[domain]
        clipped = pd.to_numeric(df[raw_col], errors="coerce").clip(
            upper=timepoint.domain_clip_upper
        )
        df[domain] = (clipped >= 1).astype(int)

    cog_numeric = pd.to_numeric(df[timepoint.cognitive_col], errors="coerce")
    df["cognitive"] = (
        cog_numeric < timepoint.cognitive_impairment_cutoff
    ).astype(int)

    df["ndi"] = (df[domain_cols].max(axis=1) >= 1).astype(int)

    selected_columns = list(feature_cols) + list(tasks)
    return df[selected_columns].reset_index(drop=True)
