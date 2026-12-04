"""CLI entry point for cohort overview and Table 1 baseline statistics."""

from __future__ import annotations

import argparse

from fup_prediction.config import DEFAULT_PATH_CONFIG, PathConfig
from fup_prediction.pipeline import run_statistics_pipeline


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the argument parser for Table 1 cohort statistics."""
    parser = argparse.ArgumentParser(
        description=(
            "Compute cohort survival/follow-up rates and Table 1 baseline "
            "statistical comparisons (Mann-Whitney U and Yates Chi-square)."
        )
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
        "--followup_file",
        type=str,
        default=DEFAULT_PATH_CONFIG.followup_filename,
        help=(
            "Follow-up CSV filename inside data_dir "
            "(default: followupPrediction.csv)."
        ),
    )
    parser.add_argument(
        "--statusscores_file",
        type=str,
        default=DEFAULT_PATH_CONFIG.statusscores_filename,
        help=(
            "SCP status scores CSV filename inside data_dir "
            "(default: statusscores.csv)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments and run the Table 1 statistics pipeline."""
    args = build_arg_parser().parse_args(argv)
    path_config = PathConfig(
        data_dir=args.data_dir,
        followup_filename=args.followup_file,
        statusscores_filename=args.statusscores_file,
    )
    run_statistics_pipeline(path_config)


if __name__ == "__main__":
    main()
