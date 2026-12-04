"""Evaluation metrics and SHAP visualization subpackage."""

from fup_prediction.evaluation.metrics import (
    BinaryMetrics,
    CVSummary,
    aggregate_fold_metrics,
    compute_confusion_metrics,
    evaluate_predictions,
    format_metric,
)
from fup_prediction.evaluation.visualization import ShapAccumulator

__all__ = [
    "BinaryMetrics",
    "CVSummary",
    "ShapAccumulator",
    "aggregate_fold_metrics",
    "compute_confusion_metrics",
    "evaluate_predictions",
    "format_metric",
]
