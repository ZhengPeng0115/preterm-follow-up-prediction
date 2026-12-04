"""Table 1 baseline characteristic comparisons between follow-up groups."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class Table1Variable:
    """Specification for a single baseline characteristic row in Table 1."""

    label: str
    column: str
    var_type: str
    presentation: str


DEFAULT_TABLE1_VARIABLES: tuple[Table1Variable, ...] = (
    Table1Variable("Inborn", "Inborn_MMC", "binary", "n_pct"),
    Table1Variable(
        "Inborn (Perinatal NICU center)", "Inborn_NICU", "binary", "n_pct"
    ),
    Table1Variable("Gender (% male)", "Gender", "binary", "n_pct"),
    Table1Variable(
        "Birth weight (grams)", "BW", "continuous", "mean_sd_and_median"
    ),
    Table1Variable(
        "Gestational age (days)", "GA", "continuous", "mean_sd_and_median"
    ),
    Table1Variable("Gestational age <28 weeks", "GA_lt_28w", "binary", "n_pct"),
    Table1Variable("SGA (<10th percentile)", "SGA_P10", "binary", "n_pct"),
    Table1Variable("Singleton", "Multiple_birth", "binary", "n_pct"),
    Table1Variable("Caesarean section", "Mode_delivery", "binary", "n_pct"),
    Table1Variable(
        "Antenatal corticosteroids", "CCS_any", "binary", "n_pct"
    ),
    Table1Variable("Apgar 5 min", "Apgar_5min", "continuous", "median_iqr_int"),
    Table1Variable(
        "Socio-economic status",
        "SES",
        "continuous",
        "mean_sd_and_median_2dec",
    ),
    Table1Variable(
        "Days ventilation", "Ventilation_days", "continuous", "median_iqr_int"
    ),
    Table1Variable(
        "Surgically treated PDA", "PDA_ligatie", "binary", "n_pct"
    ),
    Table1Variable(
        "Severe brain injury (IVH-34)", "IVH_34", "binary", "n_pct"
    ),
    Table1Variable("Laparotomy", "Laparotomie", "binary", "n_pct"),
    Table1Variable("Laser therapy for ROP", "ROP", "binary", "n_pct"),
)


def format_p_value(p_value: float | None) -> str:
    """Format a p-value in scientific publication style."""
    if p_value is None or np.isnan(p_value):
        return "NA"
    if p_value < 0.001:
        return "<0.001"
    return f"{p_value:.3f}"


def calculate_table1_row(
    s_with: pd.Series,
    s_without: pd.Series,
    var_type: str,
) -> dict[str, str | float]:
    """Compute summary statistics and hypothesis tests for two cohort groups.

    Uses Pearson's Chi-square test with Yates' continuity correction for
    binary variables and the two-sided Mann-Whitney U test for continuous
    variables.

    Args:
        s_with: Values for children with follow-up.
        s_without: Values for children without follow-up.
        var_type: Variable type, either ``"binary"`` or ``"continuous"``.

    Returns:
        Dictionary of formatted summary strings and test p-values.

    Raises:
        ValueError: If ``var_type`` is not ``"binary"`` or ``"continuous"``.
    """
    w1 = s_with.dropna()
    w0 = s_without.dropna()
    n1, n0 = len(w1), len(w0)

    if var_type == "binary":
        c1 = int((w1 == 1).sum())
        c0 = int((w0 == 1).sum())
        pct1 = (c1 / n1 * 100.0) if n1 > 0 else 0.0
        pct0 = (c0 / n0 * 100.0) if n0 > 0 else 0.0

        table = [[c1, n1 - c1], [c0, n0 - c0]]
        _, p_yates, _, _ = stats.chi2_contingency(table, correction=True)
        _, p_pearson, _, _ = stats.chi2_contingency(table, correction=False)
        _, p_fisher = stats.fisher_exact(table)

        return {
            "with_str": f"{c1} ({pct1:.1f}%)",
            "without_str": f"{c0} ({pct0:.1f}%)",
            "p_primary": float(p_yates),
            "p_primary_str": format_p_value(float(p_yates)),
            "primary_test": "Chi^2 (Yates)",
            "p_pearson_str": format_p_value(float(p_pearson)),
            "p_fisher_str": format_p_value(float(p_fisher)),
        }

    if var_type == "continuous":
        m1, sd1 = float(w1.mean()), float(w1.std())
        m0, sd0 = float(w0.mean()), float(w0.std())
        med1 = float(w1.median())
        q1_1 = float(w1.quantile(0.25))
        q3_1 = float(w1.quantile(0.75))
        med0 = float(w0.median())
        q1_0 = float(w0.quantile(0.25))
        q3_0 = float(w0.quantile(0.75))

        _, p_u = stats.mannwhitneyu(w1, w0, alternative="two-sided")

        return {
            "mean_sd_with": f"{m1:.1f} ({sd1:.1f})",
            "mean_sd_without": f"{m0:.1f} ({sd0:.1f})",
            "median_iqr_with": f"{med1:.1f} [{q1_1:.1f}, {q3_1:.1f}]",
            "median_iqr_without": f"{med0:.1f} [{q1_0:.1f}, {q3_0:.1f}]",
            "median_iqr_with_int": (
                f"{int(round(med1))} [{int(round(q1_1))}, {int(round(q3_1))}]"
            ),
            "median_iqr_without_int": (
                f"{int(round(med0))} [{int(round(q1_0))}, {int(round(q3_0))}]"
            ),
            "mean_sd_with_2dec": f"{m1:.2f} ({sd1:.2f})",
            "mean_sd_without_2dec": f"{m0:.2f} ({sd0:.2f})",
            "median_iqr_with_2dec": f"{med1:.2f} [{q1_1:.2f}, {q3_1:.2f}]",
            "median_iqr_without_2dec": f"{med0:.2f} [{q1_0:.2f}, {q3_0:.2f}]",
            "p_primary": float(p_u),
            "p_primary_str": format_p_value(float(p_u)),
            "primary_test": "Mann-Whitney U",
        }

    raise ValueError(
        f"Unsupported var_type={var_type!r}. Expected 'binary' or 'continuous'."
    )


def _extract_variable_series(
    df: pd.DataFrame,
    variable: Table1Variable,
) -> pd.Series:
    """Extract or derive the comparison series for a Table 1 variable."""
    if variable.column == "GA_lt_28w":
        return (df["GA"] < 196).astype(float)
    if variable.label == "Gender (% male)":
        series = (df["Gender"] == 1).astype(float)
        series.loc[df["Gender"].isna()] = np.nan
        return series
    if variable.label == "Singleton":
        series = (df["Multiple_birth"] == 1).astype(float)
        series.loc[df["Multiple_birth"].isna()] = np.nan
        return series
    return df[variable.column]


def build_table1(
    df_survivors: pd.DataFrame,
    follow_up_mask: pd.Series,
    variables: Sequence[Table1Variable] = DEFAULT_TABLE1_VARIABLES,
) -> pd.DataFrame:
    """Construct Table 1 comparing surviving children with vs without follow-up.

    Args:
        df_survivors: Eligible surviving cohort DataFrame.
        follow_up_mask: Boolean mask indicating attendance at >= 1 follow-up.
        variables: Ordered Table 1 variable definitions.

    Returns:
        Formatted Table 1 DataFrame.
    """
    g_with = df_survivors.loc[follow_up_mask]
    g_without = df_survivors.loc[~follow_up_mask]
    col_with = f"Children with follow-up (N={len(g_with)})"
    col_without = f"Children without follow-up (N={len(g_without)})"

    records: list[dict[str, str | float]] = []

    for var in variables:
        s1 = _extract_variable_series(g_with, var)
        s0 = _extract_variable_series(g_without, var)
        row_stats = calculate_table1_row(s1, s0, var.var_type)

        if var.var_type == "binary":
            records.append(
                {
                    "Characteristic": var.label,
                    col_with: row_stats["with_str"],
                    col_without: row_stats["without_str"],
                    "p-value": row_stats["p_primary_str"],
                    "Statistical Test": row_stats["primary_test"],
                }
            )
            continue

        if var.presentation == "median_iqr_int":
            records.append(
                {
                    "Characteristic": var.label,
                    col_with: row_stats["median_iqr_with_int"],
                    col_without: row_stats["median_iqr_without_int"],
                    "p-value": row_stats["p_primary_str"],
                    "Statistical Test": "Mann-Whitney U",
                }
            )
        elif var.presentation == "mean_sd_and_median":
            records.append(
                {
                    "Characteristic": f"{var.label}, mean (SD)",
                    col_with: row_stats["mean_sd_with"],
                    col_without: row_stats["mean_sd_without"],
                    "p-value": row_stats["p_primary_str"],
                    "Statistical Test": "Mann-Whitney U",
                }
            )
            records.append(
                {
                    "Characteristic": "  - median [Q1, Q3]",
                    col_with: row_stats["median_iqr_with"],
                    col_without: row_stats["median_iqr_without"],
                    "p-value": row_stats["p_primary_str"],
                    "Statistical Test": "Mann-Whitney U",
                }
            )
        elif var.presentation == "mean_sd_and_median_2dec":
            records.append(
                {
                    "Characteristic": f"{var.label}, mean (SD)",
                    col_with: row_stats["mean_sd_with_2dec"],
                    col_without: row_stats["mean_sd_without_2dec"],
                    "p-value": row_stats["p_primary_str"],
                    "Statistical Test": "Mann-Whitney U",
                }
            )
            records.append(
                {
                    "Characteristic": "  - median [Q1, Q3]",
                    col_with: row_stats["median_iqr_with_2dec"],
                    col_without: row_stats["median_iqr_without_2dec"],
                    "p-value": row_stats["p_primary_str"],
                    "Statistical Test": "Mann-Whitney U",
                }
            )
        else:
            raise ValueError(
                f"Unsupported presentation style: {var.presentation!r}"
            )

    return pd.DataFrame(records)
