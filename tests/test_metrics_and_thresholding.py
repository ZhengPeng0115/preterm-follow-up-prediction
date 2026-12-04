"""Unit tests for binary classification metrics and threshold optimization."""

from __future__ import annotations

import unittest

import numpy as np

from fup_prediction.evaluation.metrics import (
    BinaryMetrics,
    aggregate_fold_metrics,
    compute_confusion_metrics,
    evaluate_predictions,
    format_metric,
)
from fup_prediction.modeling.thresholding import find_optimal_threshold


class TestBinaryMetrics(unittest.TestCase):
    """Tests for confusion metrics, aggregation, and formatting."""

    def test_compute_confusion_metrics_standard_case(self) -> None:
        y_true = np.array([1, 1, 0, 0, 1, 0])
        y_pred = np.array([1, 0, 0, 1, 1, 0])
        # TP=2, FN=1, TN=2, FP=1
        sens, spec, ppv, npv = compute_confusion_metrics(y_true, y_pred)
        self.assertAlmostEqual(sens, 2 / 3)
        self.assertAlmostEqual(spec, 2 / 3)
        self.assertAlmostEqual(ppv, 2 / 3)
        self.assertAlmostEqual(npv, 2 / 3)

    def test_compute_confusion_metrics_zero_denominator_returns_nan(self) -> None:
        y_true = np.array([1, 1, 0, 0])
        y_pred = np.array([0, 0, 0, 0])
        sens, spec, ppv, npv = compute_confusion_metrics(y_true, y_pred)
        self.assertEqual(sens, 0.0)
        self.assertEqual(spec, 1.0)
        self.assertTrue(np.isnan(ppv))
        self.assertAlmostEqual(npv, 0.5)

    def test_evaluate_predictions_and_aggregate(self) -> None:
        m1 = evaluate_predictions(
            np.array([0, 0, 1, 1]),
            np.array([0.1, 0.2, 0.8, 0.9]),
            threshold=0.5,
        )
        self.assertEqual(m1.roc_auc, 1.0)
        self.assertEqual(m1.balanced_accuracy, 1.0)

        m2 = BinaryMetrics(
            roc_auc=0.8,
            balanced_accuracy=0.6,
            sensitivity=0.5,
            specificity=0.7,
            ppv=np.nan,
            npv=0.6,
        )
        summary = aggregate_fold_metrics(
            [{"ndi": m1}, {"ndi": m2}], tasks=["ndi"]
        )
        self.assertAlmostEqual(summary.mean_auc["ndi"], 0.9)
        self.assertAlmostEqual(summary.std_auc["ndi"], 0.1)
        self.assertAlmostEqual(summary.mean_ppv["ndi"], 1.0)
        self.assertEqual(format_metric(0.754, 0.046), "0.75 ±0.05")


class TestThresholding(unittest.TestCase):
    """Tests for balanced-accuracy threshold grid search."""

    def test_find_optimal_threshold_selects_earliest_maximum(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_proba = np.array([0.10, 0.20, 0.80, 0.90])
        # All thresholds in [0.21, 0.80] yield balanced accuracy 1.0;
        # earliest grid point in linspace(0.01, 0.99, 99) is 0.21.
        thresh = find_optimal_threshold(y_true, y_proba)
        self.assertAlmostEqual(thresh, 0.21)


if __name__ == "__main__":
    unittest.main()
