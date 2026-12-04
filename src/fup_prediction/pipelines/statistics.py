"""End-to-end cohort overview and Table 1 baseline statistics pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fup_prediction.analysis.cohort_stats import (
    CohortSummary,
    summarize_cohort_followup,
)
from fup_prediction.analysis.table1 import build_table1
from fup_prediction.config import (
    DEFAULT_FOLLOWUP_CSV,
    DEFAULT_STATUSSCORES_CSV,
    STATISTICS_NUMERIC_COLUMNS,
)
from fup_prediction.data.loader import (
    coerce_numeric_columns,
    filter_eligible_cohort,
    load_raw_dataset,
    replace_sentinels,
)
from fup_prediction.features.ses import lookup_ses


def prepare_statistics_dataframe(
    followup_csv: str | Path = DEFAULT_FOLLOWUP_CSV,
    statusscores_csv: str | Path = DEFAULT_STATUSSCORES_CSV,
) -> pd.DataFrame:
    """Load, clean, coerce numerics, and append SES scores for Table 1.

    Preserves the exact preprocessing sequence of the original statistics
    script (computing SES on the sentinel-cleaned dataset before cohort
    eligibility filtering).

    Args:
        followup_csv: Path to ``followupPrediction.csv``.
        statusscores_csv: Path to ``statusscores.csv``.

    Returns:
        Preprocessed full dataset with numeric columns and ``SES`` appended.
    """
    df_raw = load_raw_dataset(followup_csv)
    df_clean = replace_sentinels(df_raw)
    df_numeric = coerce_numeric_columns(df_clean, STATISTICS_NUMERIC_COLUMNS)
    df_numeric["SES"] = lookup_ses(
        df_numeric[["Year_admission", "Postal_code"]],
        statusscores_path=statusscores_csv,
    )
    return df_numeric


def run_cohort_statistics(
    followup_csv: str | Path = DEFAULT_FOLLOWUP_CSV,
    statusscores_csv: str | Path = DEFAULT_STATUSSCORES_CSV,
    verbose: bool = True,
) -> tuple[CohortSummary, pd.DataFrame]:
    """Compute cohort follow-up summary and Table 1 baseline comparison.

    Args:
        followup_csv: Path to ``followupPrediction.csv``.
        statusscores_csv: Path to ``statusscores.csv``.
        verbose: Whether to print formatted cohort overview and Table 1.

    Returns:
        Tuple of ``(cohort_summary, table1_dataframe)``.
    """
    df = prepare_statistics_dataframe(
        followup_csv=followup_csv,
        statusscores_csv=statusscores_csv,
    )
    cohort = filter_eligible_cohort(df)
    summary, survivors, any_followup = summarize_cohort_followup(cohort)
    table1 = build_table1(survivors, any_followup)

    if verbose:
        print("=" * 90)
        print(
            "STUDY COHORT: "
            f"{summary.n_admitted:,} INCLUDED INFANTS "
            "(Active_and_NICU == 1 & Cong_letaal == 0)"
        )
        print("=" * 90)
        print("\nCohort Overview:")
        print(f"  - Admitted to NICU (included): {summary.n_admitted}")
        print(f"  - Died: {summary.n_died} ({summary.pct_died:.1f}%)")
        print(
            f"  - Eligible for outpatient follow-up: {summary.n_eligible}"
        )
        print(
            f"  - Follow-up at 2 years: {summary.followup_counts['2y']} "
            f"({summary.followup_rate('2y'):.1f}%)"
        )
        print(
            f"  - Follow-up at 5 years: {summary.followup_counts['5y']} "
            f"({summary.followup_rate('5y'):.1f}%)"
        )
        print(
            f"  - Follow-up at 8 years: {summary.followup_counts['8y']} "
            f"({summary.followup_rate('8y'):.1f}%)"
        )
        print(
            "  - Children with follow-up (>= 1 timepoint): "
            f"{summary.n_with_followup} ({summary.pct_with_followup:.1f}%)"
        )
        print(
            "  - Children without follow-up: "
            f"{summary.n_without_followup} "
            f"({summary.pct_without_followup:.1f}%)"
        )

        print("\n" + "=" * 90)
        print(
            "Table 1. Baseline characteristics for children "
            "with and without follow-up"
        )
        print(
            "Methods: Mann-Whitney U for continuous variables; "
            "Chi^2 for binary variables"
        )
        print("=" * 90)
        print(table1.to_string(index=False))

    return summary, table1
