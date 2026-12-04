"""Unit tests for SES lookup and domain feature engineering."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from fup_prediction.features.engineering import (
    assemble_feature_list,
    engineer_features,
    get_full_clinical_features,
    has_intermediate_features,
)
from fup_prediction.features.ses import lookup_ses


class TestLookupSES(unittest.TestCase):
    """Tests for Dutch SCP SES lookup across editions and missing values."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.ses_path = Path(self._tmpdir.name) / "statusscores.csv"
        pd.DataFrame(
            {
                "pcnr": [1000, 2000, 5213],
                "statusscore06": [0.1, 1.1, -0.5],
                "statusscore10": [0.2, 1.2, -0.4],
                "statusscore14": [0.3, 1.3, -0.3],
                "statusscore16": [0.4, 1.4, -0.2],
                "statusscore17": [0.5, 1.5, -0.1],
            }
        ).to_csv(self.ses_path, index=False)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_edition_mapping_sentinel_mode_and_unmatched_median(self) -> None:
        df = pd.DataFrame(
            {
                "Year_admission": [2008, 2012, 2014, 2016, 2018, 2018, 2018],
                "Postal_code": [1000, 1000, 2000, 2000, 1000, 9999, 8888],
            },
            index=[10, 11, 12, 13, 14, 15, 16],
        )
        # Mode of valid postal codes is 1000 (appears 3 times).
        # Row 15 (9999) -> mode 1000 in 2018 -> 0.5
        # Matched scores: [0.1, 0.2, 1.3, 1.4, 0.5, 0.5] -> median = 0.5
        # Row 16 (8888, unmatched) -> median = 0.5
        ses = lookup_ses(df, statusscores_path=self.ses_path)
        self.assertEqual(list(ses.index), list(df.index))
        np.testing.assert_allclose(
            ses.values, [0.1, 0.2, 1.3, 1.4, 0.5, 0.5, 0.5]
        )

    def test_fallback_postal_code_when_all_missing(self) -> None:
        df = pd.DataFrame(
            {
                "Year_admission": [2009, 2017],
                "Postal_code": [999, "9999"],
            }
        )
        ses = lookup_ses(df, statusscores_path=self.ses_path)
        np.testing.assert_allclose(ses.values, [-0.5, -0.1])


class TestFeatureEngineering(unittest.TestCase):
    """Tests for domain feature engineering and feature-list helpers."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.ses_path = Path(self._tmpdir.name) / "statusscores.csv"
        pd.DataFrame(
            {
                "pcnr": [1000],
                "statusscore06": [0.25],
                "statusscore10": [0.25],
                "statusscore14": [0.25],
                "statusscore16": [0.25],
                "statusscore17": [0.25],
            }
        ).to_csv(self.ses_path, index=False)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_engineer_features_computes_derived_and_drops_excluded(self) -> None:
        df = pd.DataFrame(
            {
                "ID": [1, 2],
                "Died": [0, 0],
                "Active_and_NICU": [1, 1],
                "Cong_letaal": [0, 0],
                "Age_Mother": [30.0, 28.0],
                "Pariteit": [1.0, 0.0],
                "Ventilation_days": [10.0, 5.0],
                "GA": [200.0, 200.0],
                "Opleiding_M_LNR": [3.0, 2.0],
                "Opleiding_P_LNR": [4.0, 2.0],
                "Year_admission": [2015, 2017],
                "Postal_code": [1000, 1000],
                "Gestational_age_weeks": [28, 28],
                "Gestational_age_days": [4, 4],
                "SGA_P10": [0, 1],
                "SGA_P3": [0, 0],
                "Ventilation_NICU": [1, 1],
                "y2_BSID3NL_composiet_cognitie_cor": [95, 80],
            }
        )
        original = df.copy()
        engineered = engineer_features(df, statusscores_path=self.ses_path)

        pd.testing.assert_frame_equal(df, original)
        np.testing.assert_allclose(
            engineered["Age_Mother_Parity"].values, [60.0, 28.0]
        )
        np.testing.assert_allclose(
            engineered["VentilationperGA"].values, [0.05, 0.025]
        )
        np.testing.assert_allclose(
            engineered["Pedu_effect"].values, [7.0, 4.0]
        )
        np.testing.assert_allclose(engineered["SES"].values, [0.25, 0.25])

        for dropped in ("ID", "Died", "Postal_code", "Opleiding_M_LNR"):
            self.assertNotIn(dropped, engineered.columns)

        clinical = get_full_clinical_features(engineered)
        self.assertNotIn("y2_BSID3NL_composiet_cognitie_cor", clinical)
        self.assertEqual(
            clinical[-4:],
            ["Age_Mother_Parity", "VentilationperGA", "Pedu_effect", "SES"],
        )

    def test_assemble_and_detect_intermediate_features(self) -> None:
        base = ["GA", "BW"]
        extra = ["y2_BSID3NL_composiet_cognitie_cor"]
        combined = assemble_feature_list(base, extra)
        self.assertEqual(combined, ["y2_BSID3NL_composiet_cognitie_cor", "GA", "BW"])
        self.assertEqual(base, ["GA", "BW"])
        self.assertFalse(has_intermediate_features(base))
        self.assertTrue(has_intermediate_features(combined))


if __name__ == "__main__":
    unittest.main()
