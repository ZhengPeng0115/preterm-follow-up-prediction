"""Integration and regression tests against the real study dataset."""

from __future__ import annotations

from pathlib import Path
import unittest

from fup_prediction.config import (
    DEFAULT_FOLLOWUP_CSV,
    DEFAULT_STATUSSCORES_CSV,
    DEFAULT_TIMEPOINTS,
    ExperimentConfig,
)
from fup_prediction.data.cohort import prepare_timepoint_dataset
from fup_prediction.features.engineering import get_full_clinical_features
from fup_prediction.pipelines.prediction import prepare_prediction_dataframe
from fup_prediction.pipelines.statistics import run_cohort_statistics

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FOLLOWUP = PROJECT_ROOT / DEFAULT_FOLLOWUP_CSV
DATA_SES = PROJECT_ROOT / DEFAULT_STATUSSCORES_CSV


@unittest.skipUnless(
    DATA_FOLLOWUP.exists() and DATA_SES.exists(),
    "Study CSV datasets not available in data/ directory.",
)
class TestRealDataRegression(unittest.TestCase):
    """Verify exact reproducibility of cohort counts, Table 1, and datasets."""

    def test_cohort_statistics_match_baseline(self) -> None:
        summary, table1 = run_cohort_statistics(
            followup_csv=DATA_FOLLOWUP,
            statusscores_csv=DATA_SES,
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
        self.assertEqual(
            by_char.loc["Laparotomy", "p-value"],
            "<0.001",
        )

    def test_prediction_dataset_shapes_and_feature_order(self) -> None:
        cfg = ExperimentConfig(
            followup_csv=DATA_FOLLOWUP,
            statusscores_csv=DATA_SES,
        )
        df_ready = prepare_prediction_dataframe(cfg)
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
                df_ready, full_features, cfg.tasks, tp
            )
            exp_rows, exp_cog, exp_ndi = expected[tp.name]
            self.assertEqual(len(df_tp), exp_rows)
            self.assertEqual(int(df_tp["cognitive"].sum()), exp_cog)
            self.assertEqual(int(df_tp["ndi"].sum()), exp_ndi)
            self.assertEqual(
                list(df_tp.columns),
                full_features + list(cfg.tasks),
            )


if __name__ == "__main__":
    unittest.main()
