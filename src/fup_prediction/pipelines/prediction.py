"""End-to-end multi-year neurodevelopmental prediction experiment pipeline."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from fup_prediction.config import (
    CaseConfig,
    ExperimentConfig,
    GUIDELINE_BASE_FEATURES,
)
from fup_prediction.data.cohort import prepare_timepoint_dataset
from fup_prediction.data.loader import (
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
from fup_prediction.modeling.cv import run_nested_cv


def prepare_prediction_dataframe(config: ExperimentConfig) -> pd.DataFrame:
    """Load, filter, clean, and engineer the cohort dataset for modeling.

    Args:
        config: Experiment configuration containing CSV file paths.

    Returns:
        Engineered cohort DataFrame ready for timepoint splitting.
    """
    df_raw = load_raw_dataset(config.followup_csv)
    df_eligible = filter_eligible_cohort(df_raw)
    df_clean = replace_sentinels(df_eligible)
    return engineer_features(
        df_clean,
        statusscores_path=config.statusscores_csv,
    )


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


def run_prediction_experiments(
    config: ExperimentConfig | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Execute all configured cases across follow-up timepoints and settings.

    Args:
        config: Optional :class:`ExperimentConfig`; defaults to the paper setup.
        verbose: Whether to print detailed progress and summary tables.

    Returns:
        Summary comparison DataFrame across all cases, timepoints, settings,
        and tasks.
    """
    cfg = config or ExperimentConfig()
    df_ready = prepare_prediction_dataframe(cfg)
    full_clinical_features = get_full_clinical_features(df_ready)

    comparison_records: list[dict[str, str]] = []

    for case in cfg.cases:
        base_features = _resolve_base_features(case, full_clinical_features)
        if verbose:
            print(f"\n{'=' * 75}")
            print(
                f"=== {case.case_id}: {case.name} "
                f"(Model: {case.model_name}) ==="
            )
            print(f"{'=' * 75}")

        for timepoint in cfg.timepoints:
            # 1. Clinical features only
            feature_cols_clin = list(base_features)
            df_clin = prepare_timepoint_dataset(
                df_ready, feature_cols_clin, cfg.tasks, timepoint
            )
            if verbose:
                print(
                    f"\n--- {timepoint.name} | Clinical Only | "
                    f"{case.case_id}: {case.name} ---"
                )
            summary_clin = run_nested_cv(
                df=df_clin,
                features=feature_cols_clin,
                tasks=cfg.tasks,
                desc=f"{case.prefix}_{timepoint.name}_clin",
                model_name=case.model_name,
                categorical_features=cfg.categorical_features,
                cv_config=cfg.cv,
                figures_dir=cfg.figures_dir,
                save_shap_plots=cfg.save_shap_plots,
            )
            if verbose:
                _print_cv_summary(case.model_name, cfg.tasks, summary_clin)
            comparison_records.extend(
                _build_comparison_rows(
                    case,
                    timepoint.name,
                    "Clinical Only",
                    cfg.tasks,
                    summary_clin,
                )
            )

            # 2. Clinical + Intermediate follow-up features (5y and 8y)
            if timepoint.has_intermediate_setting:
                feature_cols_all = assemble_feature_list(
                    base_features, extra_features=timepoint.extra_features
                )
                df_all = prepare_timepoint_dataset(
                    df_ready, feature_cols_all, cfg.tasks, timepoint
                )
                if verbose:
                    print(
                        f"\n--- {timepoint.name} | Clinical + Intermediate | "
                        f"{case.case_id}: {case.name} ---"
                    )
                summary_inter = run_nested_cv(
                    df=df_all,
                    features=feature_cols_all,
                    tasks=cfg.tasks,
                    desc=f"{case.prefix}_{timepoint.name}_clin+inter",
                    model_name=case.model_name,
                    categorical_features=cfg.categorical_features,
                    cv_config=cfg.cv,
                    figures_dir=cfg.figures_dir,
                    save_shap_plots=cfg.save_shap_plots,
                )
                if verbose:
                    _print_cv_summary(case.model_name, cfg.tasks, summary_inter)
                comparison_records.extend(
                    _build_comparison_rows(
                        case,
                        timepoint.name,
                        "Clinical + Intermediate",
                        cfg.tasks,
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
