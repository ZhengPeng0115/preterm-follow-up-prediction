"""Unit tests for data loading, cleaning, and timepoint cohort preparation."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from fup_prediction.config import TimepointConfig
from fup_prediction.data.cohort import (
    compute_complete_followup_mask,
    prepare_timepoint_dataset,
)
from fup_prediction.data.loader import (
    coerce_numeric_columns,
    filter_eligible_cohort,
    replace_sentinels,
)


class TestDataLoader(unittest.TestCase):
    """Tests for sentinel cleaning, cohort filtering, and numeric coercion."""

    def test_replace_sentinels_is_non_destructive(self) -> None:
        df = pd.DataFrame(
            {
                "a": ["#NULL!", "10", "999", "9999"],
                "b": [1, 999, 9999, 5],
            }
        )
        original = df.copy()
        cleaned = replace_sentinels(df)

        pd.testing.assert_frame_equal(df, original)
        self.assertTrue(pd.isna(cleaned.loc[0, "a"]))
        self.assertEqual(cleaned.loc[1, "a"], "10")
        self.assertTrue(pd.isna(cleaned.loc[2, "a"]))
        self.assertTrue(pd.isna(cleaned.loc[3, "a"]))
        self.assertTrue(pd.isna(cleaned.loc[1, "b"]))
        self.assertTrue(pd.isna(cleaned.loc[2, "b"]))
        self.assertEqual(cleaned.loc[3, "b"], 5)

    def test_filter_eligible_cohort_resets_index(self) -> None:
        df = pd.DataFrame(
            {
                "ID": [10, 20, 30, 40],
                "Active_and_NICU": [1, 0, 1, 1],
                "Cong_letaal": [0, 0, 1, 0],
            }
        )
        eligible = filter_eligible_cohort(df)
        self.assertEqual(list(eligible["ID"]), [10, 40])
        self.assertEqual(list(eligible.index), [0, 1])

    def test_coerce_numeric_columns_handles_missing_and_invalid(self) -> None:
        df = pd.DataFrame({"x": ["1.5", "bad", None], "y": ["keep", "a", "b"]})
        coerced = coerce_numeric_columns(df, ["x", "nonexistent"])
        self.assertAlmostEqual(coerced.loc[0, "x"], 1.5)
        self.assertTrue(np.isnan(coerced.loc[1, "x"]))
        self.assertEqual(coerced.loc[0, "y"], "keep")


class TestCohortPreparation(unittest.TestCase):
    """Tests for timepoint filtering and binary/NDI target computation."""

    def setUp(self) -> None:
        self.timepoint = TimepointConfig(
            name="2y",
            neurology_col="neuro_2y",
            vision_col="vis_2y",
            hearing_col="hear_2y",
            cognitive_col="cog_2y",
        )
        self.df = pd.DataFrame(
            {
                "GA": [190, 200, 185, 195, 180],
                "BW": [1000, 1200, 900, 1100, 800],
                "neuro_2y": [0, 2, 3, 0, 999],
                "vis_2y": [0, 0, 0, 0, 0],
                "hear_2y": [0, 0, 1, 0, 0],
                "cog_2y": [95, 90, 100, 80, 95],
            }
        )

    def test_complete_followup_mask_excludes_codes_at_or_above_500(self) -> None:
        mask = compute_complete_followup_mask(self.df, self.timepoint)
        self.assertEqual(mask.tolist(), [True, True, True, True, False])

    def test_prepare_timepoint_dataset_builds_cognitive_and_ndi(self) -> None:
        out = prepare_timepoint_dataset(
            self.df,
            feature_cols=["BW", "GA"],
            tasks=["cognitive", "ndi"],
            timepoint=self.timepoint,
        )
        self.assertEqual(list(out.columns), ["BW", "GA", "cognitive", "ndi"])
        self.assertEqual(len(out), 4)
        # Row 0: healthy (0, 0)
        # Row 1: neurology=2 -> ndi=1, cog=90 -> cognitive=0
        # Row 2: neurology=3 (clipped to 2) & hearing=1 -> ndi=1, cognitive=0
        # Row 3: cog=80 (<85) -> cognitive=1, ndi=1
        self.assertEqual(out["cognitive"].tolist(), [0, 0, 0, 1])
        self.assertEqual(out["ndi"].tolist(), [0, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
