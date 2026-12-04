"""CLI entry point for multi-year neurodevelopmental prediction experiments."""

from __future__ import annotations

import argparse

from fup_prediction.config import (
    CVConfig,
    DEFAULT_CV_CONFIG,
    DEFAULT_PATH_CONFIG,
    ExperimentConfig,
    PathConfig,
    resolve_cases,
    resolve_timepoints,
)
from fup_prediction.pipeline import run_prediction_pipeline


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the argument parser for prediction experiments."""
    parser = argparse.ArgumentParser(
        description=(
            "End-to-end nested cross-validation pipeline for multi-year "
            "neurodevelopmental follow-up prediction (2y, 5y, 8y)."
        )
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["all"],
        help=(
            "Comparison cases to run: 'case1' (LogReg Guideline), "
            "'case2' (LogReg Full), 'case3' (XGBoost Full), or 'all' "
            "(default: all)."
        ),
    )
    parser.add_argument(
        "--timepoints",
        nargs="+",
        default=["all"],
        help=(
            "Follow-up timepoints to evaluate: '2y', '5y', '8y', or 'all' "
            "(default: all)."
        ),
    )
    parser.add_argument(
        "--kfolds",
        type=int,
        default=DEFAULT_CV_CONFIG.n_outer_splits,
        help="Number of outer stratified CV folds (default: 5).",
    )
    parser.add_argument(
        "--inner_folds",
        type=int,
        default=DEFAULT_CV_CONFIG.n_inner_splits,
        help="Number of inner CV folds for tuning & thresholding (default: 3).",
    )
    parser.add_argument(
        "--n_iter",
        type=int,
        default=DEFAULT_CV_CONFIG.n_search_iter,
        help="BayesSearchCV iterations per fold/task (default: 20).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_CV_CONFIG.random_state,
        help="Random seed for reproducible CV and search (default: 22).",
    )
    parser.add_argument(
        "--no_shap_plots",
        action="store_true",
        help="Skip exporting SHAP beeswarm PNG figures.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=DEFAULT_PATH_CONFIG.data_dir,
        help=(
            "Directory containing followupPrediction.csv and "
            "statusscores.csv (default: data)."
        ),
    )
    parser.add_argument(
        "--figures_dir",
        type=str,
        default=DEFAULT_PATH_CONFIG.figures_dir,
        help="Directory for saving SHAP beeswarm figures (default: figures).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments and run the multi-year prediction pipeline."""
    args = build_arg_parser().parse_args(argv)

    path_config = PathConfig(
        data_dir=args.data_dir,
        figures_dir=args.figures_dir,
    )
    cv_config = CVConfig(
        n_outer_splits=args.kfolds,
        n_inner_splits=args.inner_folds,
        n_search_iter=args.n_iter,
        random_state=args.seed,
    )
    exp_config = ExperimentConfig(
        paths=path_config,
        cv=cv_config,
        cases=resolve_cases(args.cases),
        timepoints=resolve_timepoints(args.timepoints),
        save_shap_plots=not args.no_shap_plots,
    )

    run_prediction_pipeline(exp_config)


if __name__ == "__main__":
    main()
