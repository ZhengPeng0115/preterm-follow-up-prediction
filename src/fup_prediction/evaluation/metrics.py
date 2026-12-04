"""Binary classification metrics and cross-validation aggregation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


@dataclass(frozen=True)
class BinaryMetrics:
    """Evaluation metrics for a single binary classification fold and task."""

    roc_auc: float
    balanced_accuracy: float
    sensitivity: float
    specificity: float
    ppv: float
    npv: float


@dataclass(frozen=True)
class CVSummary:
    """Mean and standard deviation of metrics aggregated across CV folds."""

    mean_auc: dict[str, float]
    std_auc: dict[str, float]
    mean_balanced: dict[str, float]
    std_balanced: dict[str, float]
    mean_sens: dict[str, float]
    std_sens: dict[str, float]
    mean_spec: dict[str, float]
    std_spec: dict[str, float]
    mean_ppv: dict[str, float]
    std_ppv: dict[str, float]
    mean_npv: dict[str, float]
    std_npv: dict[str, float]


def compute_confusion_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[float, float, float, float]:
    """Compute sensitivity, specificity, PPV, and NPV from binary predictions.

    Returns ``np.nan`` for any metric whose denominator is zero.

    Args:
        y_true: Ground-truth binary labels (0 or 1).
        y_pred: Predicted binary labels (0 or 1).

    Returns:
        Tuple of ``(sensitivity, specificity, ppv, npv)``.
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    tp = int(np.sum((y_true_arr == 1) & (y_pred_arr == 1)))
    tn = int(np.sum((y_true_arr == 0) & (y_pred_arr == 0)))
    fp = int(np.sum((y_true_arr == 0) & (y_pred_arr == 1)))
    fn = int(np.sum((y_true_arr == 1) & (y_pred_arr == 0)))

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    ppv = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan
    return sensitivity, specificity, ppv, npv


def evaluate_predictions(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
) -> BinaryMetrics:
    """Evaluate predicted probabilities at a fixed decision threshold.

    Args:
        y_true: Ground-truth binary labels.
        y_proba: Predicted positive-class probabilities.
        threshold: Probability cutoff for positive class assignment.

    Returns:
        :class:`BinaryMetrics` containing thresholded and ranking metrics.
    """
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    sensitivity, specificity, ppv, npv = compute_confusion_metrics(
        y_true, y_pred
    )
    return BinaryMetrics(
        roc_auc=float(roc_auc_score(y_true, y_proba)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        sensitivity=float(sensitivity),
        specificity=float(specificity),
        ppv=float(ppv),
        npv=float(npv),
    )


def aggregate_fold_metrics(
    fold_results: Sequence[Mapping[str, BinaryMetrics]],
    tasks: Sequence[str],
) -> CVSummary:
    """Aggregate per-fold task metrics into fold means and standard deviations.

    Args:
        fold_results: Sequence of fold dictionaries mapping task name to
            :class:`BinaryMetrics`.
        tasks: Ordered list of evaluated task names.

    Returns:
        :class:`CVSummary` across all folds.
    """
    return CVSummary(
        mean_auc={
            t: float(np.mean([fold[t].roc_auc for fold in fold_results]))
            for t in tasks
        },
        std_auc={
            t: float(np.std([fold[t].roc_auc for fold in fold_results]))
            for t in tasks
        },
        mean_balanced={
            t: float(
                np.mean([fold[t].balanced_accuracy for fold in fold_results])
            )
            for t in tasks
        },
        std_balanced={
            t: float(
                np.std([fold[t].balanced_accuracy for fold in fold_results])
            )
            for t in tasks
        },
        mean_sens={
            t: float(np.nanmean([fold[t].sensitivity for fold in fold_results]))
            for t in tasks
        },
        std_sens={
            t: float(np.nanstd([fold[t].sensitivity for fold in fold_results]))
            for t in tasks
        },
        mean_spec={
            t: float(np.nanmean([fold[t].specificity for fold in fold_results]))
            for t in tasks
        },
        std_spec={
            t: float(np.nanstd([fold[t].specificity for fold in fold_results]))
            for t in tasks
        },
        mean_ppv={
            t: float(np.nanmean([fold[t].ppv for fold in fold_results]))
            for t in tasks
        },
        std_ppv={
            t: float(np.nanstd([fold[t].ppv for fold in fold_results]))
            for t in tasks
        },
        mean_npv={
            t: float(np.nanmean([fold[t].npv for fold in fold_results]))
            for t in tasks
        },
        std_npv={
            t: float(np.nanstd([fold[t].npv for fold in fold_results]))
            for t in tasks
        },
    )


def format_metric(mean: float, std: float) -> str:
    """Format mean and standard deviation as ``'0.00 ±0.00'``."""
    return f"{mean:.2f} ±{std:.2f}"
