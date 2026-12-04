"""Command-line interface for multi-year follow-up prediction and analysis."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from fup_prediction.config import (
    CVConfig,
    DEFAULT_FIGURES_DIR,
    DEFAULT_FOLLOWUP_CSV,
    DEFAULT_STATUSSCORES_CSV,
    ExperimentConfig,
)
from fup_prediction.pipelines.prediction import run_prediction_experiments
from fup_prediction.pipelines.statistics import run_cohort_statistics


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="fup-prediction",
        description=(
            "Multi-year neurodevelopmental follow-up prediction and "
            "Table 1 cohort statistical analysis."
        ),
    )
    parser.add_argument(
        "--followup-csv",
        type=Path,
        default=DEFAULT_FOLLOWUP_CSV,
        help="Path to followupPrediction.csv (default: data/followupPrediction.csv).",
    )
    parser.add_argument(
        "--statusscores-csv",
        type=Path,
        default=DEFAULT_STATUSSCORES_CSV,
        help="Path to statusscores.csv (default: data/statusscores.csv).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    predict_parser = subparsers.add_parser(
        "predict",
        help="Run nested cross-validation prediction experiments.",
    )
    _add_prediction_args(predict_parser)

    subparsers.add_parser(
        "stats",
        help="Run cohort overview and Table 1 baseline statistical analysis.",
    )

    all_parser = subparsers.add_parser(
        "all",
        help="Run both Table 1 statistics and prediction experiments.",
    )
    _add_prediction_args(all_parser)

    return parser


def _add_prediction_args(parser: argparse.ArgumentParser) -> None:
    """Attach prediction-specific CLI flags to a subparser."""
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help="Directory for saving SHAP beeswarm plots (default: figures).",
    )
    parser.add_argument(
        "--kfolds",
        type=int,
        default=5,
        help="Number of outer stratified CV folds (default: 5).",
    )
    parser.add_argument(
        "--n-iter",
        type=int,
        default=20,
        help="Number of BayesSearchCV iterations per fold/task (default: 20).",
    )
    parser.add_argument(
        "--no-shap-plots",
        action="store_true",
        help="Skip saving SHAP beeswarm PNG figures.",
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch the requested pipeline."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command in ("stats", "all"):
        run_cohort_statistics(
            followup_csv=args.followup_csv,
            statusscores_csv=args.statusscores_csv,
        )

    if args.command in ("predict", "all"):
        cv_config = CVConfig(
            n_outer_splits=args.kfolds,
            n_search_iter=args.n_iter,
        )
        exp_config = ExperimentConfig(
            followup_csv=args.followup_csv,
            statusscores_csv=args.statusscores_csv,
            figures_dir=args.figures_dir,
            cv=cv_config,
            save_shap_plots=not args.no_shap_plots,
        )
        run_prediction_experiments(exp_config)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
