"""Tests for configuration dataclasses, path resolution, and CLI resolvers."""

from __future__ import annotations

from pathlib import Path
import unittest

from fup_prediction.config import (
    DEFAULT_CASES,
    DEFAULT_TIMEPOINTS,
    PathConfig,
    resolve_cases,
    resolve_timepoints,
)
import run_prediction
import run_statistics


class TestConfigAndCLI(unittest.TestCase):
    """Verify PathConfig, case/timepoint alias resolution, and CLI parsers."""

    def test_path_config_properties(self) -> None:
        paths = PathConfig(data_dir="custom_data", figures_dir="custom_figs")
        self.assertEqual(
            paths.followup_csv, Path("custom_data") / "followupPrediction.csv"
        )
        self.assertEqual(
            paths.statusscores_csv, Path("custom_data") / "statusscores.csv"
        )
        self.assertEqual(paths.figures_path, Path("custom_figs"))

    def test_resolve_cases_aliases_and_all(self) -> None:
        self.assertEqual(resolve_cases(["all"]), DEFAULT_CASES)
        self.assertEqual(resolve_cases(None), DEFAULT_CASES)
        resolved = resolve_cases(["guideline", "xgb", "case1"])
        self.assertEqual([c.key for c in resolved], ["case1", "case3"])
        self.assertEqual(resolve_cases(["nonexistent"]), DEFAULT_CASES)

    def test_resolve_timepoints_aliases_and_all(self) -> None:
        self.assertEqual(resolve_timepoints(["all"]), DEFAULT_TIMEPOINTS)
        resolved = resolve_timepoints(["24m", "8", "2y"])
        self.assertEqual([t.name for t in resolved], ["2y", "8y"])
        self.assertEqual(resolve_timepoints(["invalid"]), DEFAULT_TIMEPOINTS)

    def test_cli_parsers_parse_defaults_and_overrides(self) -> None:
        pred_args = run_prediction.build_arg_parser().parse_args(
            ["--cases", "case3", "--timepoints", "5y", "--no_shap_plots"]
        )
        self.assertEqual(pred_args.cases, ["case3"])
        self.assertEqual(pred_args.timepoints, ["5y"])
        self.assertTrue(pred_args.no_shap_plots)

        stats_args = run_statistics.build_arg_parser().parse_args(
            ["--data_dir", "my_data"]
        )
        self.assertEqual(stats_args.data_dir, "my_data")


if __name__ == "__main__":
    unittest.main()
