"""Evaluation metrics and SHAP explainability subpackage."""

from fup_prediction.evaluation.explainability import ShapAccumulator
from fup_prediction.evaluation.metrics import (
    BinaryMetrics,
    CVSummary,
    aggregate_fold_metrics,
    compute_confusion_metrics,
    evaluate_predictions,
    format_metric,
)

__all__ = [
    "BinaryMetrics",
    "CVSummary",
    "ShapAccumulator",
    "aggregate_fold_metrics",
    "compute_confusion_metrics",
    "evaluate_predictions",
    "format_metric",
]
