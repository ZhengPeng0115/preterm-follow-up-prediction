"""High-level orchestration for prediction experiments and Table 1 analysis."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from fup_prediction.analysis.cohort_stats import (
    CohortSummary,
    summarize_cohort_followup,
)
from fup_prediction.analysis.table1 import build_table1
from fup_prediction.config import (
    CaseConfig,
    DEFAULT_EXPERIMENT_CONFIG,
    DEFAULT_PATH_CONFIG,
    ExperimentConfig,
    GUIDELINE_BASE_FEATURES,
    PathConfig,
    STATISTICS_NUMERIC_COLUMNS,
)
from fup_prediction.data.cohort import prepare_timepoint_dataset
from fup_prediction.data.loader import (
    coerce_numeric_columns,
    filter_eligible_cohort,
    load_raw_dataset,
    replace_sentinels,
)
from fup_prediction.evaluation.metrics import CVSummary, format_metric
from fup_prediction.features.engineering import (
    assemble_feature_list,
    engineer_features,
    get_full_clinical_features,
)
from fup_prediction.features.ses import lookup_ses
from fup_prediction.training.cross_validation import run_nested_cv


def prepare_prediction_dataframe(
    path_config: PathConfig = DEFAULT_PATH_CONFIG,
) -> pd.DataFrame:
    """Load, filter, clean, and engineer the cohort dataset for modeling.

    Args:
        path_config: Filesystem configuration containing dataset paths.

    Returns:
        Engineered cohort DataFrame ready for timepoint extraction.
    """
    df_raw = load_raw_dataset(path_config.followup_csv)
    df_eligible = filter_eligible_cohort(df_raw)
    df_clean = replace_sentinels(df_eligible)
    return engineer_features(
        df_clean,
        statusscores_path=path_config.statusscores_csv,
    )


def prepare_statistics_dataframe(
    path_config: PathConfig = DEFAULT_PATH_CONFIG,
) -> pd.DataFrame:
    """Load, clean, coerce numerics, and append SES scores for Table 1.

    Preserves the exact preprocessing sequence of the original cohort
    statistics script (computing SES on the sentinel-cleaned dataset before
    cohort eligibility filtering).

    Args:
        path_config: Filesystem configuration containing dataset paths.

    Returns:
        Preprocessed full dataset with numeric columns and ``SES`` appended.
    """
    df_raw = load_raw_dataset(path_config.followup_csv)
    df_clean = replace_sentinels(df_raw)
    df_numeric = coerce_numeric_columns(df_clean, STATISTICS_NUMERIC_COLUMNS)
    df_numeric["SES"] = lookup_ses(
        df_numeric[["Year_admission", "Postal_code"]],
        statusscores_path=path_config.statusscores_csv,
    )
    return df_numeric


def _resolve_base_features(
    case: CaseConfig,
    full_clinical_features: Sequence[str],
) -> list[str]:
    """Resolve base feature list for a modeling comparison case."""
    if case.feature_set == "guideline":
        return list(GUIDELINE_BASE_FEATURES)
    if case.feature_set == "full":
        return list(full_clinical_features)
    raise ValueError(
        f"Unknown feature_set={case.feature_set!r} in case {case.case_id!r}."
    )


def _print_cv_summary(
    model_name: str,
    tasks: Sequence[str],
    summary: CVSummary,
) -> None:
    """Print per-task aggregated metrics for a single CV run."""
    print(f"\nAggregate results for model: {model_name}")
    for task in tasks:
        auc = format_metric(summary.mean_auc[task], summary.std_auc[task])
        bal = format_metric(
            summary.mean_balanced[task], summary.std_balanced[task]
        )
        sens = format_metric(summary.mean_sens[task], summary.std_sens[task])
        spec = format_metric(summary.mean_spec[task], summary.std_spec[task])
        ppv = format_metric(summary.mean_ppv[task], summary.std_ppv[task])
        npv = format_metric(summary.mean_npv[task], summary.std_npv[task])
        print(
            f"{task}: auc {auc}, balanced accuracy {bal}, "
            f"sensitivity {sens}, specificity {spec}, PPV {ppv}, NPV {npv}"
        )


def _build_comparison_rows(
    case: CaseConfig,
    timepoint_name: str,
    setting: str,
    tasks: Sequence[str],
    summary: CVSummary,
) -> list[dict[str, str]]:
    """Convert a CVSummary into comparison table row dictionaries."""
    rows: list[dict[str, str]] = []
    for task in tasks:
        rows.append(
            {
                "Case": case.case_id,
                "Model": case.model_name,
                "Features": case.feature_label,
                "Timepoint": timepoint_name,
                "Setting": setting,
                "Task": task,
                "AUC": format_metric(
                    summary.mean_auc[task], summary.std_auc[task]
                ),
                "Balanced Acc": format_metric(
                    summary.mean_balanced[task], summary.std_balanced[task]
                ),
                "Sensitivity": format_metric(
                    summary.mean_sens[task], summary.std_sens[task]
                ),
                "Specificity": format_metric(
                    summary.mean_spec[task], summary.std_spec[task]
                ),
                "PPV": format_metric(
                    summary.mean_ppv[task], summary.std_ppv[task]
                ),
                "NPV": format_metric(
                    summary.mean_npv[task], summary.std_npv[task]
                ),
            }
        )
    return rows


def run_prediction_pipeline(
    config: ExperimentConfig = DEFAULT_EXPERIMENT_CONFIG,
    verbose: bool = True,
) -> pd.DataFrame:
    """Execute configured prediction cases across timepoints and settings.

    Args:
        config: :class:`ExperimentConfig` specifying paths, cases, timepoints,
            and nested CV settings.
        verbose: Whether to print detailed progress and summary tables.

    Returns:
        Summary comparison DataFrame across all evaluated runs and tasks.
    """
    df_ready = prepare_prediction_dataframe(config.paths)
    full_clinical_features = get_full_clinical_features(df_ready)

    comparison_records: list[dict[str, str]] = []

    for case in config.cases:
        base_features = _resolve_base_features(case, full_clinical_features)
        if verbose:
            print(f"\n{'=' * 75}")
            print(
                f"=== {case.case_id}: {case.name} "
                f"(Model: {case.model_name}) ==="
            )
            print(f"{'=' * 75}")

        for timepoint in config.timepoints:
            # 1. Clinical features only
            feature_cols_clin = list(base_features)
            df_clin = prepare_timepoint_dataset(
                df_ready, feature_cols_clin, config.tasks, timepoint
            )
            if verbose:
                print(
                    f"\n--- {timepoint.name} | Clinical Only | "
                    f"{case.case_id}: {case.name} ---"
                )
            summary_clin = run_nested_cv(
                df=df_clin,
                features=feature_cols_clin,
                tasks=config.tasks,
                desc=f"{case.prefix}_{timepoint.name}_clin",
                model_name=case.model_name,
                categorical_features=config.categorical_features,
                cv_config=config.cv,
                figures_dir=config.paths.figures_dir,
                save_shap_plots=config.save_shap_plots,
            )
            if verbose:
                _print_cv_summary(case.model_name, config.tasks, summary_clin)
            comparison_records.extend(
                _build_comparison_rows(
                    case,
                    timepoint.name,
                    "Clinical Only",
                    config.tasks,
                    summary_clin,
                )
            )

            # 2. Clinical + Intermediate follow-up features (5y and 8y)
            if timepoint.has_intermediate_setting:
                feature_cols_all = assemble_feature_list(
                    base_features, extra_features=timepoint.extra_features
                )
                df_all = prepare_timepoint_dataset(
                    df_ready, feature_cols_all, config.tasks, timepoint
                )
                if verbose:
                    print(
                        f"\n--- {timepoint.name} | Clinical + Intermediate | "
                        f"{case.case_id}: {case.name} ---"
                    )
                summary_inter = run_nested_cv(
                    df=df_all,
                    features=feature_cols_all,
                    tasks=config.tasks,
                    desc=f"{case.prefix}_{timepoint.name}_clin+inter",
                    model_name=case.model_name,
                    categorical_features=config.categorical_features,
                    cv_config=config.cv,
                    figures_dir=config.paths.figures_dir,
                    save_shap_plots=config.save_shap_plots,
                )
                if verbose:
                    _print_cv_summary(
                        case.model_name, config.tasks, summary_inter
                    )
                comparison_records.extend(
                    _build_comparison_rows(
                        case,
                        timepoint.name,
                        "Clinical + Intermediate",
                        config.tasks,
                        summary_inter,
                    )
                )

    df_comparison = pd.DataFrame(comparison_records)
    if verbose:
        print("\n" + "=" * 115)
        print("=== SUMMARY COMPARISON TABLE ACROSS ALL THREE CASES ===")
        print("=" * 115)
        print(df_comparison.to_string(index=False))

    return df_comparison


def run_statistics_pipeline(
    path_config: PathConfig = DEFAULT_PATH_CONFIG,
    verbose: bool = True,
) -> tuple[CohortSummary, pd.DataFrame]:
    """Compute cohort follow-up summary and Table 1 baseline comparison.

    Args:
        path_config: Filesystem configuration containing dataset paths.
        verbose: Whether to print formatted cohort overview and Table 1.

    Returns:
        Tuple of ``(cohort_summary, table1_dataframe)``.
    """
    df = prepare_statistics_dataframe(path_config)
    cohort = filter_eligible_cohort(df)
    summary, survivors, any_followup = summarize_cohort_followup(cohort)
    table1 = build_table1(survivors, any_followup)

    if verbose:
        print("=" * 90)
        print(
            "STUDY COHORT: "
            f"{summary.n_admitted:,} INCLUDED INFANTS "
            "(Active_and_NICU == 1 & Cong_letaal == 0)"
        )
        print("=" * 90)
        print("\nCohort Overview:")
        print(f"  - Admitted to NICU (included): {summary.n_admitted}")
        print(f"  - Died: {summary.n_died} ({summary.pct_died:.1f}%)")
        print(f"  - Eligible for outpatient follow-up: {summary.n_eligible}")
        print(
            f"  - Follow-up at 2 years: {summary.followup_counts['2y']} "
            f"({summary.followup_rate('2y'):.1f}%)"
        )
        print(
            f"  - Follow-up at 5 years: {summary.followup_counts['5y']} "
            f"({summary.followup_rate('5y'):.1f}%)"
        )
        print(
            f"  - Follow-up at 8 years: {summary.followup_counts['8y']} "
            f"({summary.followup_rate('8y'):.1f}%)"
        )
        print(
            "  - Children with follow-up (>= 1 timepoint): "
            f"{summary.n_with_followup} ({summary.pct_with_followup:.1f}%)"
        )
        print(
            "  - Children without follow-up: "
            f"{summary.n_without_followup} "
            f"({summary.pct_without_followup:.1f}%)"
        )

        print("\n" + "=" * 90)
        print(
            "Table 1. Baseline characteristics for children "
            "with and without follow-up"
        )
        print(
            "Methods: Mann-Whitney U for continuous variables; "
            "Chi^2 for binary variables"
        )
        print("=" * 90)
        print(table1.to_string(index=False))

    return summary, table1
