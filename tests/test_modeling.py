"""Unit tests for fold preprocessing, model factory, and synthetic nested CV."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from fup_prediction.config import CVConfig
from fup_prediction.modeling.cv import run_nested_cv
from fup_prediction.modeling.factory import build_model_spec
from fup_prediction.modeling.preprocessing import (
    FoldPreprocessor,
    coerce_feature_frame,
)


class TestFoldPreprocessor(unittest.TestCase):
    """Tests for leak-free fold imputation and optional standardization."""

    def test_median_and_mode_imputation_without_test_leakage(self) -> None:
        train_df = pd.DataFrame(
            {
                "cont": [10.0, 20.0, 30.0, np.nan],
                "cat": [1.0, 1.0, 0.0, np.nan],
            }
        )
        test_df = pd.DataFrame(
            {
                "cont": [np.nan, 1000.0],
                "cat": [np.nan, 0.0],
            }
        )
        prep = FoldPreprocessor(
            features=["cont", "cat"],
            categorical_features={"cat"},
            scale_features=False,
        )
        x_train = prep.fit_transform(train_df)
        x_test = prep.transform(test_df)

        # Train median is 20.0; train mode is 1.0 (unaffected by test 1000.0).
        np.testing.assert_allclose(x_train[:, 0], [10.0, 20.0, 30.0, 20.0])
        np.testing.assert_allclose(x_train[:, 1], [1.0, 1.0, 0.0, 1.0])
        np.testing.assert_allclose(x_test[:, 0], [20.0, 1000.0])
        np.testing.assert_allclose(x_test[:, 1], [1.0, 0.0])

    def test_optional_scaling_standardizes_training_fold(self) -> None:
        train_df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
        test_df = pd.DataFrame({"a": [2.5]})
        prep = FoldPreprocessor(features=["a"], scale_features=True)
        x_train = prep.fit_transform(train_df)
        x_test = prep.transform(test_df)

        self.assertAlmostEqual(float(np.mean(x_train)), 0.0, places=6)
        self.assertAlmostEqual(float(np.std(x_train)), 1.0, places=6)
        self.assertAlmostEqual(float(x_test[0, 0]), 0.0, places=6)

    def test_coerce_feature_frame(self) -> None:
        df = pd.DataFrame({"a": ["1", "bad"], "b": [2, 3]})
        coerced = coerce_feature_frame(df, ["b", "a"])
        self.assertEqual(list(coerced.columns), ["b", "a"])
        self.assertTrue(np.isnan(coerced.loc[1, "a"]))


class TestModelFactoryAndCV(unittest.TestCase):
    """Tests for model specifications and end-to-end synthetic nested CV."""

    def test_build_model_spec_options_and_validation(self) -> None:
        cfg = CVConfig()
        logreg_spec = build_model_spec("logreg", False, cfg)
        self.assertTrue(logreg_spec.requires_scaling)
        self.assertFalse(logreg_spec.supports_tree_shap)
        self.assertIn("C", logreg_spec.search_spaces)

        xgb_clin = build_model_spec("xgboost", False, cfg)
        self.assertFalse(xgb_clin.requires_scaling)
        self.assertTrue(xgb_clin.supports_tree_shap)
        self.assertIn("reg_alpha", xgb_clin.search_spaces)

        xgb_inter = build_model_spec("xgboost", True, cfg)
        self.assertNotIn("reg_alpha", xgb_inter.search_spaces)

        with self.assertRaises(ValueError):
            build_model_spec("unknown_model", False, cfg)

    def test_run_nested_cv_smoke_logreg_and_xgboost(self) -> None:
        rng = np.random.default_rng(42)
        n_samples = 40
        f1 = rng.normal(size=n_samples)
        f2 = rng.integers(0, 2, size=n_samples).astype(float)
        y_cog = (f1 + 0.5 * f2 > 0.2).astype(int)
        y_ndi = np.maximum(y_cog, (f1 > 0.0).astype(int))
        f1[0] = np.nan
        f2[1] = np.nan

        df = pd.DataFrame(
            {"f1": f1, "f2": f2, "cognitive": y_cog, "ndi": y_ndi}
        )
        fast_cv = CVConfig(
            n_outer_splits=2,
            n_inner_splits=2,
            n_search_iter=2,
            random_state=22,
            n_jobs=1,
            shap_dpi=72,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            res_lr = run_nested_cv(
                df=df,
                features=["f1", "f2"],
                tasks=["cognitive", "ndi"],
                desc="smoke_lr",
                model_name="logreg",
                categorical_features={"f2"},
                cv_config=fast_cv,
                figures_dir=tmpdir,
            )
            self.assertGreaterEqual(res_lr.mean_auc["ndi"], 0.0)
            self.assertLessEqual(res_lr.mean_auc["ndi"], 1.0)

            res_xgb = run_nested_cv(
                df=df,
                features=["f1", "f2"],
                tasks=["cognitive", "ndi"],
                desc="smoke_xgb",
                model_name="xgboost",
                categorical_features={"f2"},
                cv_config=fast_cv,
                figures_dir=tmpdir,
                save_shap_plots=True,
            )
            self.assertGreaterEqual(res_xgb.mean_auc["cognitive"], 0.0)
            self.assertTrue(
                (Path(tmpdir) / "Feature_importance_smoke_xgb_ndi.png").exists()
            )
            self.assertTrue(
                (
                    Path(tmpdir)
                    / "Feature_importance_smoke_xgb_cognitive.png"
                ).exists()
            )


if __name__ == "__main__":
    unittest.main()
