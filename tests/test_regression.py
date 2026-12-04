"""Integration and regression tests against the real study dataset."""

from __future__ import annotations

from pathlib import Path
import unittest

from fup_prediction.config import (
    DEFAULT_TASKS,
    DEFAULT_TIMEPOINTS,
    PathConfig,
)
from fup_prediction.data.cohort import prepare_timepoint_dataset
from fup_prediction.features.engineering import get_full_clinical_features
from fup_prediction.pipeline import (
    prepare_prediction_dataframe,
    run_statistics_pipeline,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_PATHS = PathConfig(data_dir=str(PROJECT_ROOT / "data"))


@unittest.skipUnless(
    TEST_PATHS.followup_csv.exists() and TEST_PATHS.statusscores_csv.exists(),
    "Study CSV datasets not available in data/ directory.",
)
class TestRealDataRegression(unittest.TestCase):
    """Verify exact reproducibility of cohort counts, Table 1, and datasets."""

    def test_cohort_statistics_match_baseline(self) -> None:
        summary, table1 = run_statistics_pipeline(
            path_config=TEST_PATHS,
            verbose=False,
        )
        self.assertEqual(summary.n_admitted, 1142)
        self.assertEqual(summary.n_died, 121)
        self.assertEqual(summary.n_eligible, 1021)
        self.assertEqual(summary.followup_counts["2y"], 681)
        self.assertEqual(summary.followup_counts["5y"], 644)
        self.assertEqual(summary.followup_counts["8y"], 513)
        self.assertEqual(summary.n_with_followup, 746)
        self.assertEqual(summary.n_without_followup, 275)

        col_with = "Children with follow-up (N=746)"
        col_without = "Children without follow-up (N=275)"
        by_char = table1.set_index("Characteristic")

        self.assertEqual(by_char.loc["Inborn", col_with], "694 (93.0%)")
        self.assertEqual(by_char.loc["Inborn", "p-value"], "1.000")
        self.assertEqual(
            by_char.loc["Birth weight (grams), mean (SD)", col_with],
            "1065.6 (272.1)",
        )
        self.assertEqual(
            by_char.loc["Socio-economic status, mean (SD)", col_with],
            "0.07 (0.98)",
        )
        self.assertEqual(
            by_char.loc["Socio-economic status, mean (SD)", col_without],
            "-0.43 (1.17)",
        )
        self.assertEqual(
            by_char.loc["Socio-economic status, mean (SD)", "p-value"],
            "<0.001",
        )
        self.assertEqual(by_char.loc["Laparotomy", "p-value"], "<0.001")

    def test_prediction_dataset_shapes_and_feature_order(self) -> None:
        df_ready = prepare_prediction_dataframe(TEST_PATHS)
        self.assertEqual(len(df_ready), 1142)

        full_features = get_full_clinical_features(df_ready)
        self.assertEqual(
            full_features[-4:],
            ["Age_Mother_Parity", "VentilationperGA", "Pedu_effect", "SES"],
        )

        # Counts match original FUP_paper.py (which filters on complete
        # domain scores without pre-filtering Died == 0).
        expected = {
            "2y": (682, 98, 194),
            "5y": (645, 127, 274),
            "8y": (514, 105, 228),
        }
        for tp in DEFAULT_TIMEPOINTS:
            df_tp = prepare_timepoint_dataset(
                df_ready, full_features, DEFAULT_TASKS, tp
            )
            exp_rows, exp_cog, exp_ndi = expected[tp.name]
            self.assertEqual(len(df_tp), exp_rows)
            self.assertEqual(int(df_tp["cognitive"].sum()), exp_cog)
            self.assertEqual(int(df_tp["ndi"].sum()), exp_ndi)
            self.assertEqual(
                list(df_tp.columns),
                full_features + list(DEFAULT_TASKS),
            )


if __name__ == "__main__":
    unittest.main()
