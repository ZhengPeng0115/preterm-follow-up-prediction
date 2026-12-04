# Preterm Follow-Up Prediction: Multi-Year Neurodevelopmental Outcome Pipeline

End-to-end machine learning and cohort analysis pipeline for predicting neurodevelopmental outcomes (**Cognitive Impairment** and composite **Neurodevelopmental Impairment, NDI**) at **2, 5, and 8 years of age** in very preterm infants (<30 weeks gestation), combining leak-free nested cross-validation, Bayesian hyperparameter optimization, out-of-fold threshold tuning, TreeSHAP feature explainability, and Table 1 baseline statistical comparisons.

## Project Structure

```text
preterm-follow-up-prediction/
├── fup_prediction/                # Production Python package (PEP 8, modular)
│   ├── __init__.py                # Public configs, dataclasses, and pipeline exports
│   ├── config.py                  # Typed dataclasses & canonical case/timepoint registries
│   ├── pipeline.py                # High-level orchestration for prediction & Table 1 stats
│   ├── data/
│   │   ├── loader.py              # CSV loading, sentinel cleaning, cohort eligibility filters
│   │   └── cohort.py              # Complete 4-domain masking & binary/NDI target building
│   ├── features/
│   │   ├── ses.py                 # Dutch SCP Socio-Economic Status (SES) lookup
│   │   └── engineering.py         # Domain feature creation & feature-set assembly
│   ├── models/
│   │   └── factory.py             # Estimator & BayesSearchCV search-space factory
│   ├── training/
│   │   ├── preprocessing.py       # Leak-free fold median/mode imputation & scaling
│   │   ├── thresholding.py        # Leak-free inner-CV OOF balanced-accuracy thresholding
│   │   └── cross_validation.py    # Nested stratified cross-validation engine
│   ├── evaluation/
│   │   ├── metrics.py             # AUC, balanced accuracy, sens/spec/PPV/NPV & aggregation
│   │   └── visualization.py       # TreeSHAP accumulation & beeswarm plot export
│   └── analysis/
│       ├── cohort_stats.py        # NICU survival and 2y/5y/8y follow-up rate summaries
│       └── table1.py              # Table 1 comparisons (Mann-Whitney U, Yates Chi-square)
├── tests/                         # Separate unit & regression test suite
│   ├── test_config.py
│   ├── test_data.py
│   ├── test_features.py
│   ├── test_training.py
│   ├── test_evaluation.py
│   ├── test_analysis.py
│   └── test_regression.py
├── run_prediction.py              # CLI: Nested CV experiments (Case 1-3, 2y/5y/8y) & SHAP plots
├── run_statistics.py              # CLI: Cohort overview & Table 1 baseline statistical analysis
├── requirements.txt               # Python runtime dependencies
├── data/                          # Empty placeholder for local CSV datasets (excluded from Git)
└── figures/                       # Generated SHAP beeswarm plots (Case 3 XGBoost)
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

Place `followupPrediction.csv` and `statusscores.csv` under `data/` (excluded from Git for data privacy).

### 1. Run Cohort Overview & Table 1 Statistics

```bash
python run_statistics.py
```

### 2. Run Multi-Year Prediction Experiments

```bash
# Run all three comparison cases (Case 1: LogReg Guideline, Case 2: LogReg Full, Case 3: XGBoost Full)
# across 2y, 5y, and 8y (Clinical Only and Clinical + Intermediate settings)
python run_prediction.py

# Run specific cases or timepoints
python run_prediction.py --cases case3 --timepoints 5y 8y

# Skip SHAP plot export
python run_prediction.py --no_shap_plots
```

### 3. Python API

```python
from fup_prediction import (
    ExperimentConfig,
    PathConfig,
    run_prediction_pipeline,
    run_statistics_pipeline,
)

summary, table1 = run_statistics_pipeline(PathConfig(data_dir="data"))
comparison_df = run_prediction_pipeline(ExperimentConfig())
```

## Running Tests

Production code (`fup_prediction/`) and tests (`tests/`) are strictly separated. Run the full test suite directly from the repository root with:

```bash
python -m unittest discover -s tests -v
```
