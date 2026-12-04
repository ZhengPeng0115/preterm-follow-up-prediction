"""Leak-free decision threshold optimization maximizing balanced accuracy."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from fup_prediction.config import CVConfig


def find_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold_min: float = 0.01,
    threshold_max: float = 0.99,
    threshold_steps: int = 99,
) -> float:
    """Select the probability cutoff that maximizes balanced accuracy.

    Evaluates a uniform grid of candidate thresholds; on ties, the earliest
    (lowest) threshold achieving the maximum balanced accuracy is retained.

    Args:
        y_true: Ground-truth binary labels.
        y_proba: Predicted positive-class probabilities.
        threshold_min: Lower bound of the threshold grid.
        threshold_max: Upper bound of the threshold grid.
        threshold_steps: Number of grid points.

    Returns:
        Optimal classification threshold.
    """
    thresholds = np.linspace(threshold_min, threshold_max, threshold_steps)
    best_bal = -1.0
    best_thresh = 0.5
    probas = np.asarray(y_proba)

    for thresh in thresholds:
        pred_bin = (probas >= thresh).astype(int)
        bal = float(balanced_accuracy_score(y_true, pred_bin))
        if bal > best_bal:
            best_bal = bal
            best_thresh = float(thresh)

    return best_thresh


def tune_threshold_oof(
    estimator: Any,
    x_train: np.ndarray,
    y_train: np.ndarray,
    cv_config: CVConfig,
) -> float:
    """Tune classification threshold using out-of-fold inner CV probabilities.

    Args:
        estimator: Fitted estimator whose hyperparameters are cloned by
            ``cross_val_predict``.
        x_train: Preprocessed training feature matrix.
        y_train: Binary training labels.
        cv_config: Cross-validation and threshold grid configuration.

    Returns:
        Training-derived optimal threshold for evaluating the outer test fold.
    """
    inner_cv = StratifiedKFold(
        n_splits=cv_config.n_inner_splits,
        shuffle=True,
        random_state=cv_config.random_state,
    )
    oof_probas = cross_val_predict(
        estimator,
        x_train,
        y_train,
        cv=inner_cv,
        method="predict_proba",
        n_jobs=cv_config.n_jobs,
    )[:, 1]
    return find_optimal_threshold(
        y_train,
        oof_probas,
        threshold_min=cv_config.threshold_min,
        threshold_max=cv_config.threshold_max,
        threshold_steps=cv_config.threshold_steps,
    )
