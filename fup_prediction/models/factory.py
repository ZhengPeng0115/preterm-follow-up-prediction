"""Estimator and Bayesian hyperparameter search-space factory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from skopt import BayesSearchCV
from skopt.space import Integer, Real
from xgboost import XGBClassifier

from fup_prediction.config import CVConfig


@dataclass(frozen=True)
class ModelSpec:
    """Bundled estimator, search space, and model capability flags."""

    estimator: Any
    search_spaces: dict[str, Any]
    requires_scaling: bool
    supports_tree_shap: bool


def _xgboost_search_spaces(is_intermediate: bool) -> dict[str, Any]:
    """Return XGBoost Bayesian search spaces for clinical vs intermediate sets."""
    if is_intermediate:
        return {
            "learning_rate": Real(0.015, 0.045, prior="log-uniform"),
            "max_depth": Integer(1, 3),
            "n_estimators": Integer(100, 180),
            "min_child_weight": Integer(1, 6),
            "subsample": Real(0.70, 0.90),
            "colsample_bytree": Real(0.40, 0.75),
            "colsample_bynode": Real(0.35, 0.65),
            "reg_lambda": Real(1.0, 6.0, prior="log-uniform"),
        }
    return {
        "learning_rate": Real(0.015, 0.040, prior="log-uniform"),
        "max_depth": Integer(1, 2),
        "n_estimators": Integer(100, 180),
        "min_child_weight": Integer(3, 8),
        "subsample": Real(0.70, 0.85),
        "colsample_bytree": Real(0.25, 0.45),
        "colsample_bynode": Real(0.25, 0.50),
        "reg_lambda": Real(1.0, 15.0, prior="log-uniform"),
        "reg_alpha": Real(0.05, 3.0, prior="log-uniform"),
    }


def build_model_spec(
    model_name: str,
    is_intermediate: bool,
    cv_config: CVConfig,
) -> ModelSpec:
    """Build an estimator and hyperparameter search specification by name.

    Args:
        model_name: Supported model identifier (``"xgboost"`` or ``"logreg"``).
        is_intermediate: Whether intermediate follow-up features are included.
        cv_config: Cross-validation configuration providing seed and jobs.

    Returns:
        Configured :class:`ModelSpec`.

    Raises:
        ValueError: If ``model_name`` is not recognized.
    """
    if model_name == "xgboost":
        estimator = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_jobs=cv_config.n_jobs,
            random_state=cv_config.random_state,
        )
        return ModelSpec(
            estimator=estimator,
            search_spaces=_xgboost_search_spaces(is_intermediate),
            requires_scaling=False,
            supports_tree_shap=True,
        )

    if model_name == "logreg":
        estimator = LogisticRegression(
            random_state=cv_config.random_state,
            max_iter=1000,
        )
        return ModelSpec(
            estimator=estimator,
            search_spaces={"C": Real(1e-2, 10, prior="log-uniform")},
            requires_scaling=True,
            supports_tree_shap=False,
        )

    raise ValueError(
        f"Unsupported model_name={model_name!r}. "
        "Expected 'xgboost' or 'logreg'."
    )


def build_bayes_search(
    spec: ModelSpec,
    cv_config: CVConfig,
) -> BayesSearchCV:
    """Create a configured ``BayesSearchCV`` optimizer for a model spec.

    Args:
        spec: Model estimator and hyperparameter search space.
        cv_config: Cross-validation and search iteration settings.

    Returns:
        Unfitted :class:`skopt.BayesSearchCV` instance.
    """
    inner_cv = StratifiedKFold(
        n_splits=cv_config.n_inner_splits,
        shuffle=True,
        random_state=cv_config.random_state,
    )
    return BayesSearchCV(
        spec.estimator,
        spec.search_spaces,
        n_iter=cv_config.n_search_iter,
        scoring="roc_auc",
        cv=inner_cv,
        n_jobs=cv_config.n_jobs,
        random_state=cv_config.random_state,
        verbose=0,
        refit=True,
    )
