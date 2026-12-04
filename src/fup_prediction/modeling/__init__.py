"""Modeling, fold preprocessing, thresholding, and nested CV subpackage."""

from fup_prediction.modeling.cv import run_nested_cv
from fup_prediction.modeling.factory import (
    ModelSpec,
    build_bayes_search,
    build_model_spec,
)
from fup_prediction.modeling.preprocessing import (
    FoldPreprocessor,
    coerce_feature_frame,
)
from fup_prediction.modeling.thresholding import (
    find_optimal_threshold,
    tune_threshold_oof,
)

__all__ = [
    "FoldPreprocessor",
    "ModelSpec",
    "build_bayes_search",
    "build_model_spec",
    "coerce_feature_frame",
    "find_optimal_threshold",
    "run_nested_cv",
    "tune_threshold_oof",
]
