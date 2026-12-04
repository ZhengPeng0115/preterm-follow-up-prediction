"""Configuration constants and typed dataclasses for the FUP prediction study."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_DATA_DIR = Path("data")
DEFAULT_FIGURES_DIR = Path("figures")
DEFAULT_FOLLOWUP_CSV = DEFAULT_DATA_DIR / "followupPrediction.csv"
DEFAULT_STATUSSCORES_CSV = DEFAULT_DATA_DIR / "statusscores.csv"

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


DEFAULT_TIMEPOINTS: tuple[TimepointConfig, ...] = (
    TimepointConfig(
        name="2y",
        neurology_col="Neurologie_LNR_24",
        vision_col="Visus_LNR_24",
        hearing_col="Gehoor_LNR_24",
        cognitive_col="y2_BSID3NL_composiet_cognitie_cor",
        extra_features=(),
    ),
    TimepointConfig(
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
    TimepointConfig(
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
)

DEFAULT_CASES: tuple[CaseConfig, ...] = (
    CaseConfig(
        case_id="Case 1",
        name="LogReg (Guideline Features)",
        model_name="logreg",
        feature_set="guideline",
        prefix="case1_logreg_guild",
    ),
    CaseConfig(
        case_id="Case 2",
        name="LogReg (Full Clinical Features)",
        model_name="logreg",
        feature_set="full",
        prefix="case2_logreg_full",
    ),
    CaseConfig(
        case_id="Case 3",
        name="XGBoost (Full Clinical Features)",
        model_name="xgboost",
        feature_set="full",
        prefix="case3_xgboost_full",
    ),
)


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level configuration for running multi-year prediction experiments."""

    followup_csv: Path = DEFAULT_FOLLOWUP_CSV
    statusscores_csv: Path = DEFAULT_STATUSSCORES_CSV
    figures_dir: Path = DEFAULT_FIGURES_DIR
    tasks: tuple[str, ...] = DEFAULT_TASKS
    cv: CVConfig = field(default_factory=CVConfig)
    timepoints: tuple[TimepointConfig, ...] = DEFAULT_TIMEPOINTS
    cases: tuple[CaseConfig, ...] = DEFAULT_CASES
    categorical_features: frozenset[str] = ALL_CATEGORICAL_FEATURES
    save_shap_plots: bool = True
