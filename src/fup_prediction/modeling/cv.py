"""Nested stratified cross-validation engine."""

from __future__ import annotations

from collections.abc import Sequence, Set as AbstractSet
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from fup_prediction.config import CVConfig, DEFAULT_FIGURES_DIR
from fup_prediction.evaluation.explainability import ShapAccumulator
from fup_prediction.evaluation.metrics import (
    BinaryMetrics,
    CVSummary,
    aggregate_fold_metrics,
    evaluate_predictions,
)
from fup_prediction.features.engineering import has_intermediate_features
from fup_prediction.modeling.factory import (
    build_bayes_search,
    build_model_spec,
)
from fup_prediction.modeling.preprocessing import (
    FoldPreprocessor,
    coerce_feature_frame,
)
from fup_prediction.modeling.thresholding import tune_threshold_oof


def run_nested_cv(
    df: pd.DataFrame,
    features: Sequence[str],
    tasks: Sequence[str],
    desc: str,
    model_name: str,
    categorical_features: AbstractSet[str] = frozenset(),
    cv_config: CVConfig | None = None,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    save_shap_plots: bool = True,
) -> CVSummary:
    """Run leak-free nested cross-validation for one model and feature setting.

    For each outer fold:
      1. Fits median/mode imputers (and StandardScaler for logistic regression)
         exclusively on the outer training fold.
      2. Performs Bayesian hyperparameter optimization via inner CV per task.
      3. Determines an optimal probability threshold via out-of-fold inner CV
         predictions maximizing balanced accuracy.
      4. Evaluates each task on the held-out outer test fold using the
         training-derived threshold.
      5. Accumulates TreeSHAP explanations across outer folds for tree models.

    Args:
        df: Timepoint dataset containing ``features`` and ``tasks`` columns.
        features: Ordered list of predictor feature names.
        tasks: Target binary outcome column names.
        desc: Experiment descriptor used in SHAP plot titles and filenames.
        model_name: Model identifier (``"logreg"`` or ``"xgboost"``).
        categorical_features: Feature names imputed via mode instead of median.
        cv_config: Optional :class:`CVConfig`; uses defaults if omitted.
        figures_dir: Directory where SHAP beeswarm plots are saved.
        save_shap_plots: Whether to write SHAP PNG figures for tree models.

    Returns:
        :class:`CVSummary` with fold-aggregated mean and standard deviation
        for every metric and task.
    """
    cfg = cv_config or CVConfig()
    feature_list = list(features)
    task_list = list(tasks)

    x_df = coerce_feature_frame(df, feature_list)
    targets = {t: df[t].values.astype(int) for t in task_list}
    is_intermediate = has_intermediate_features(feature_list)

    # Validate model configuration upfront and determine model capabilities.
    prototype_spec = build_model_spec(model_name, is_intermediate, cfg)
    shap_accumulator = (
        ShapAccumulator(task_list)
        if prototype_spec.supports_tree_shap
        else None
    )

    stratify_key = (
        cfg.stratify_task
        if cfg.stratify_task in targets
        else task_list[0]
    )
    outer_kf = StratifiedKFold(
        n_splits=cfg.n_outer_splits,
        shuffle=True,
        random_state=cfg.random_state,
    )

    fold_results: list[dict[str, BinaryMetrics]] = []

    for train_idx, test_idx in outer_kf.split(x_df, targets[stratify_key]):
        preprocessor = FoldPreprocessor(
            features=feature_list,
            categorical_features=categorical_features,
            scale_features=prototype_spec.requires_scaling,
        )
        x_train = preprocessor.fit_transform(x_df.iloc[train_idx])
        x_test = preprocessor.transform(x_df.iloc[test_idx])

        fitted_models: dict[str, object] = {}
        optimal_thresholds: dict[str, float] = {}

        for task in task_list:
            y_train = targets[task][train_idx]
            spec = build_model_spec(model_name, is_intermediate, cfg)
            search = build_bayes_search(spec, cfg)
            search.fit(x_train, y_train)

            best_model = search.best_estimator_
            fitted_models[task] = best_model
            optimal_thresholds[task] = tune_threshold_oof(
                best_model, x_train, y_train, cfg
            )

        fold_task_metrics: dict[str, BinaryMetrics] = {}
        for task in task_list:
            y_test = targets[task][test_idx]
            y_proba = fitted_models[task].predict_proba(x_test)[:, 1]
            fold_task_metrics[task] = evaluate_predictions(
                y_test, y_proba, optimal_thresholds[task]
            )

        fold_results.append(fold_task_metrics)

        if shap_accumulator is not None:
            for task in task_list:
                shap_accumulator.add_fold(task, fitted_models[task], x_test)

    if shap_accumulator is not None and save_shap_plots:
        shap_accumulator.save_beeswarm_plots(
            tasks=task_list,
            feature_names=feature_list,
            desc=desc,
            figures_dir=figures_dir,
            max_display=cfg.shap_max_display,
            dpi=cfg.shap_dpi,
        )

    return aggregate_fold_metrics(fold_results, task_list)
