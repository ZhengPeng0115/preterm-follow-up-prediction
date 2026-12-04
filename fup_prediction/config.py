"""Configuration constants, typed dataclasses, and CLI resolution helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SENTINEL_VALUES: dict[str | int, float] = {
    "#NULL!": np.nan,
    9999: np.nan,
    999: np.nan,
    "9999": np.nan,
    "999": np.nan,
}

POSTAL_CODE_SENTINEL_CODES: tuple[int, ...] = (999, 9999)
DEFAULT_POSTAL_CODE_MODE = 5213

STATUS_SCORE_COLUMNS: tuple[str, ...] = (
    "statusscore06",
    "statusscore10",
    "statusscore14",
    "statusscore16",
    "statusscore17",
)

BASE_FEATURE_NOMINAL: tuple[str, ...] = (
    "Inborn_MMC",
    "Inborn_NICU",
    "Pariteit",
    "CCS_any",
    "Mode_delivery",
    "Gender",
    "Year_admission",
    "Postal_code",
    "Surfactant",
    "Post_CS",
    "Inotropie",
    "Insuline",
    "IVH_12",
    "IVH_34",
    "PDA_ligatie",
    "NEC_Bell_SIP",
    "Laparotomie",
    "ROP",
)

BASE_FEATURE_ORDINAL: tuple[str, ...] = (
    "Multiple_birth",
    "Hypoglykemie_N",
    "EOS",
    "N_LOS",
    "Opleiding_M_LNR",
    "Opleiding_P_LNR",
)

INTERMEDIATE_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "Aanvulling_Neurologie_LNR_24",
    "Aanvulling_Neurologie_LNR_5y",
    "Neurologie_LNR_24",
    "GMFCS_24",
    "Visus_LNR_24",
    "Gehoor_LNR_24",
    "Neurologie_LNR_5y",
    "GMFCS_5y",
    "Motoriek_5.5y",
    "Visus_LNR_5y",
    "Gehoor_LNR_5y",
)

ALL_CATEGORICAL_FEATURES: frozenset[str] = frozenset(
    BASE_FEATURE_NOMINAL
    + BASE_FEATURE_ORDINAL
    + INTERMEDIATE_CATEGORICAL_FEATURES
)

FEATURES_TO_REMOVE: tuple[str, ...] = (
    "Gestational_age_weeks",
    "Gestational_age_days",
    "Year_admission",
    "Postal_code",
    "SGA_P10",
    "SGA_P3",
    "Ventilation_NICU",
    "Opleiding_M_LNR",
    "Opleiding_P_LNR",
)

EXCLUDED_COLUMN_PATTERN = (
    "Died|overlijden|beschrijvend|Active|Cong_letaal|^ID$"
)
FOLLOWUP_COLUMN_PATTERN = "24|y2|5y|y5|8y|8"
INTERMEDIATE_FEATURE_TOKENS: tuple[str, ...] = ("24", "5y", "y2", "y5")

GUIDELINE_BASE_FEATURES: tuple[str, ...] = (
    "GA",
    "BW",
    "Gender",
    "CCS_any",
    "Multiple_birth",
)

DEFAULT_TASKS: tuple[str, ...] = ("cognitive", "ndi")

STATISTICS_NUMERIC_COLUMNS: tuple[str, ...] = (
    "GA",
    "BW",
    "Gender",
    "Multiple_birth",
    "Mode_delivery",
    "CCS_any",
    "Apgar_5min",
    "Ventilation_days",
    "PDA_ligatie",
    "IVH_34",
    "Laparotomie",
    "ROP",
    "Inborn_MMC",
    "Inborn_NICU",
    "SGA_P10",
    "Active_and_NICU",
    "Cong_letaal",
    "Died",
    "Neurologie_LNR_24",
    "Visus_LNR_24",
    "Gehoor_LNR_24",
    "y2_BSID3NL_composiet_cognitie_cor",
    "Neurologie_LNR_5y",
    "Visus_LNR_5y",
    "Gehoor_LNR_5y",
    "y5_TIQ",
    "Neurologie_LNR_8y",
    "Visus_LNR_8y",
    "Gehoor_LNR_8y",
    "y8_TIQ",
)


@dataclass(frozen=True)
class PathConfig:
    """Filesystem locations for input datasets and generated figures."""

    data_dir: str = "data"
    followup_filename: str = "followupPrediction.csv"
    statusscores_filename: str = "statusscores.csv"
    figures_dir: str = "figures"

    @property
    def followup_csv(self) -> Path:
        """Full path to the clinical follow-up cohort CSV file."""
        return Path(self.data_dir) / self.followup_filename

    @property
    def statusscores_csv(self) -> Path:
        """Full path to the Dutch SCP status scores CSV file."""
        return Path(self.data_dir) / self.statusscores_filename

    @property
    def figures_path(self) -> Path:
        """Path object for the SHAP figures output directory."""
        return Path(self.figures_dir)


@dataclass(frozen=True)
class CVConfig:
    """Hyperparameters governing nested cross-validation and thresholding."""

    n_outer_splits: int = 5
    n_inner_splits: int = 3
    n_search_iter: int = 20
    random_state: int = 22
    stratify_task: str = "ndi"
    n_jobs: int = -1
    threshold_min: float = 0.01
    threshold_max: float = 0.99
    threshold_steps: int = 99
    shap_max_display: int = 15
    shap_dpi: int = 400


@dataclass(frozen=True)
class TimepointConfig:
    """Follow-up timepoint specification for filtering, targets, and features."""

    name: str
    neurology_col: str
    vision_col: str
    hearing_col: str
    cognitive_col: str
    extra_features: tuple[str, ...] = ()
    valid_upper_bound: float = 500.0
    domain_clip_upper: float = 2.0
    cognitive_impairment_cutoff: float = 85.0

    @property
    def domain_columns(self) -> dict[str, str]:
        """Return mapping from standardized domain name to dataset column."""
        return {
            "neurology": self.neurology_col,
            "vision": self.vision_col,
            "hearing": self.hearing_col,
            "cognitive": self.cognitive_col,
        }

    @property
    def has_intermediate_setting(self) -> bool:
        """Return whether this timepoint includes intermediate follow-up runs."""
        return self.name != "2y"


@dataclass(frozen=True)
class CaseConfig:
    """Definition of a modeling comparison case."""

    key: str
    case_id: str
    name: str
    model_name: str
    feature_set: str
    prefix: str

    @property
    def feature_label(self) -> str:
        """Extract concise feature-set label from the case display name."""
        if "(" in self.name:
            return self.name.split(" (")[1].replace(")", "")
        return self.name


TIMEPOINT_CONFIGS: dict[str, TimepointConfig] = {
    "2y": TimepointConfig(
        name="2y",
        neurology_col="Neurologie_LNR_24",
        vision_col="Visus_LNR_24",
        hearing_col="Gehoor_LNR_24",
        cognitive_col="y2_BSID3NL_composiet_cognitie_cor",
        extra_features=(),
    ),
    "5y": TimepointConfig(
        name="5y",
        neurology_col="Neurologie_LNR_5y",
        vision_col="Visus_LNR_5y",
        hearing_col="Gehoor_LNR_5y",
        cognitive_col="y5_TIQ",
        extra_features=(
            "Aanvulling_Neurologie_LNR_24",
            "Neurologie_LNR_24",
            "GMFCS_24",
            "Visus_LNR_24",
            "Gehoor_LNR_24",
            "y2_BSID3NL_composiet_motoriek_cor",
            "y2_BSID3NL_composiet_cognitie_cor",
        ),
    ),
    "8y": TimepointConfig(
        name="8y",
        neurology_col="Neurologie_LNR_8y",
        vision_col="Visus_LNR_8y",
        hearing_col="Gehoor_LNR_8y",
        cognitive_col="y8_TIQ",
        extra_features=(
            "Aanvulling_Neurologie_LNR_24",
            "Aanvulling_Neurologie_LNR_5y",
            "Neurologie_LNR_24",
            "GMFCS_24",
            "Visus_LNR_24",
            "Gehoor_LNR_24",
            "Neurologie_LNR_5y",
            "GMFCS_5y",
            "Motoriek_5.5y",
            "Visus_LNR_5y",
            "Gehoor_LNR_5y",
            "y2_BSID3NL_composiet_motoriek_cor",
            "y2_BSID3NL_composiet_cognitie_cor",
            "mABC_5years_pscore",
            "y5_TIQ",
        ),
    ),
}

CANONICAL_TIMEPOINTS: tuple[str, ...] = ("2y", "5y", "8y")

CASE_CONFIGS: dict[str, CaseConfig] = {
    "case1": CaseConfig(
        key="case1",
        case_id="Case 1",
        name="LogReg (Guideline Features)",
        model_name="logreg",
        feature_set="guideline",
        prefix="case1_logreg_guild",
    ),
    "case2": CaseConfig(
        key="case2",
        case_id="Case 2",
        name="LogReg (Full Clinical Features)",
        model_name="logreg",
        feature_set="full",
        prefix="case2_logreg_full",
    ),
    "case3": CaseConfig(
        key="case3",
        case_id="Case 3",
        name="XGBoost (Full Clinical Features)",
        model_name="xgboost",
        feature_set="full",
        prefix="case3_xgboost_full",
    ),
}

CANONICAL_CASES: tuple[str, ...] = ("case1", "case2", "case3")

CASE_ALIASES: dict[str, str] = {
    "1": "case1",
    "logreg_guideline": "case1",
    "logreg_guild": "case1",
    "guideline": "case1",
    "2": "case2",
    "logreg_full": "case2",
    "3": "case3",
    "xgboost": "case3",
    "xgb": "case3",
    "xgboost_full": "case3",
}

DEFAULT_TIMEPOINTS: tuple[TimepointConfig, ...] = tuple(
    TIMEPOINT_CONFIGS[k] for k in CANONICAL_TIMEPOINTS
)
DEFAULT_CASES: tuple[CaseConfig, ...] = tuple(
    CASE_CONFIGS[k] for k in CANONICAL_CASES
)
DEFAULT_PATH_CONFIG = PathConfig()
DEFAULT_CV_CONFIG = CVConfig()


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level configuration for running multi-year prediction experiments."""

    paths: PathConfig = field(default_factory=PathConfig)
    tasks: tuple[str, ...] = DEFAULT_TASKS
    cv: CVConfig = field(default_factory=CVConfig)
    timepoints: tuple[TimepointConfig, ...] = DEFAULT_TIMEPOINTS
    cases: tuple[CaseConfig, ...] = DEFAULT_CASES
    categorical_features: frozenset[str] = ALL_CATEGORICAL_FEATURES
    save_shap_plots: bool = True


DEFAULT_EXPERIMENT_CONFIG = ExperimentConfig()


def resolve_cases(case_args: Sequence[str] | None) -> tuple[CaseConfig, ...]:
    """Resolve CLI case identifiers or aliases into canonical CaseConfigs.

    Args:
        case_args: Sequence of case names/aliases (e.g., ``['case1', 'xgb']``
            or ``['all']``). ``None`` selects all canonical cases.

    Returns:
        Deduplicated tuple of :class:`CaseConfig` objects in requested order.
    """
    if not case_args:
        return DEFAULT_CASES

    normalized = [str(c).lower().strip().replace("-", "_") for c in case_args]
    if "all" in normalized:
        return DEFAULT_CASES

    resolved: list[CaseConfig] = []
    seen: set[str] = set()
    for raw_arg, norm in zip(case_args, normalized):
        canonical = CASE_ALIASES.get(norm, norm)
        if canonical in CASE_CONFIGS:
            if canonical not in seen:
                seen.add(canonical)
                resolved.append(CASE_CONFIGS[canonical])
        else:
            print(f"Warning: Unknown case identifier '{raw_arg}', skipping.")

    return tuple(resolved) if resolved else DEFAULT_CASES


def resolve_timepoints(
    timepoint_args: Sequence[str] | None,
) -> tuple[TimepointConfig, ...]:
    """Resolve CLI timepoint identifiers into canonical TimepointConfigs.

    Args:
        timepoint_args: Sequence of timepoint names (e.g., ``['2y', '5y']`` or
            ``['all']``). ``None`` selects all canonical timepoints.

    Returns:
        Deduplicated tuple of :class:`TimepointConfig` objects.
    """
    if not timepoint_args:
        return DEFAULT_TIMEPOINTS

    normalized = [str(t).lower().strip() for t in timepoint_args]
    if "all" in normalized:
        return DEFAULT_TIMEPOINTS

    resolved: list[TimepointConfig] = []
    seen: set[str] = set()
    for raw_arg, norm in zip(timepoint_args, normalized):
        if norm in ("2", "24m"):
            norm = "2y"
        elif norm == "5":
            norm = "5y"
        elif norm == "8":
            norm = "8y"

        if norm in TIMEPOINT_CONFIGS:
            if norm not in seen:
                seen.add(norm)
                resolved.append(TIMEPOINT_CONFIGS[norm])
        else:
            print(f"Warning: Unknown timepoint '{raw_arg}', skipping.")

    return tuple(resolved) if resolved else DEFAULT_TIMEPOINTS
