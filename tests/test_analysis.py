"""Unit tests for cohort follow-up summary and Table 1 statistical comparisons."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from fup_prediction.analysis.cohort_stats import summarize_cohort_followup
from fup_prediction.analysis.table1 import (
    Table1Variable,
    build_table1,
    calculate_table1_row,
    format_p_value,
)
from fup_prediction.config import TimepointConfig


class TestTable1AndCohortStats(unittest.TestCase):
    """Tests for p-value formatting, hypothesis tests, and cohort summaries."""

    def test_format_p_value(self) -> None:
        self.assertEqual(format_p_value(None), "NA")
        self.assertEqual(format_p_value(float("nan")), "NA")
        self.assertEqual(format_p_value(0.0002), "<0.001")
        self.assertEqual(format_p_value(0.03456), "0.035")

    def test_calculate_table1_row_binary_and_continuous(self) -> None:
        s_with = pd.Series([1, 1, 1, 0, 0, np.nan])
        s_without = pd.Series([0, 0, 0, 0, 1])
        bin_res = calculate_table1_row(s_with, s_without, "binary")
        self.assertEqual(bin_res["with_str"], "3 (60.0%)")
        self.assertEqual(bin_res["without_str"], "1 (20.0%)")
        self.assertEqual(bin_res["primary_test"], "Chi^2 (Yates)")

        c_with = pd.Series([10.0, 20.0, 30.0])
        c_without = pd.Series([100.0, 200.0, 300.0])
        cont_res = calculate_table1_row(c_with, c_without, "continuous")
        self.assertEqual(cont_res["mean_sd_with"], "20.0 (10.0)")
        self.assertEqual(cont_res["median_iqr_with_int"], "20 [15, 25]")
        self.assertEqual(cont_res["primary_test"], "Mann-Whitney U")

        with self.assertRaises(ValueError):
            calculate_table1_row(s_with, s_without, "ordinal")

    def test_summarize_cohort_followup_and_build_table1(self) -> None:
        tp = TimepointConfig("2y", "n2", "v2", "h2", "c2")
        cohort = pd.DataFrame(
            {
                "Died": [1, 0, 0, 0, 0],
                "n2": [np.nan, 0, 1, 999, np.nan],
                "v2": [np.nan, 0, 0, 0, 0],
                "h2": [np.nan, 0, 0, 0, 0],
                "c2": [np.nan, 90, 80, 95, 100],
                "GA": [180, 190, 200, 195, 205],
                "Gender": [1, 1, 2, np.nan, 1],
                "Multiple_birth": [1, 1, 2, 1, np.nan],
                "SES": [0.1, 0.5, 0.2, -0.4, -0.8],
            }
        )
        summary, survivors, mask = summarize_cohort_followup(
            cohort, timepoints=[tp]
        )
        self.assertEqual(summary.n_admitted, 5)
        self.assertEqual(summary.n_died, 1)
        self.assertEqual(summary.n_eligible, 4)
        self.assertEqual(summary.followup_counts["2y"], 2)
        self.assertEqual(summary.n_with_followup, 2)
        self.assertEqual(summary.n_without_followup, 2)

        vars_cfg = (
            Table1Variable("Gender (% male)", "Gender", "binary", "n_pct"),
            Table1Variable("Gestational age <28 weeks", "GA_lt_28w", "binary", "n_pct"),
            Table1Variable("Singleton", "Multiple_birth", "binary", "n_pct"),
            Table1Variable(
                "Socio-economic status",
                "SES",
                "continuous",
                "mean_sd_and_median_2dec",
            ),
        )
        table = build_table1(survivors, mask, variables=vars_cfg)
        self.assertEqual(len(table), 5)
        self.assertEqual(
            table.loc[0, "Children with follow-up (N=2)"], "1 (50.0%)"
        )
        self.assertEqual(
            table.loc[0, "Children without follow-up (N=2)"], "1 (100.0%)"
        )


if __name__ == "__main__":
    unittest.main()
