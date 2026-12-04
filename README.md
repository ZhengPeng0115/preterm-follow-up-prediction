# Multi-Year Preterm Follow-Up Prediction (`fup_prediction`)

Modular Python package for predicting neurodevelopmental outcomes (cognitive impairment and composite Neurodevelopmental Impairment, NDI) at 2, 5, and 8 years of age in very preterm infants (<30 weeks gestation), together with baseline cohort and Table 1 statistical analyses.

## Project Structure

```text
.
├── pyproject.toml                       # Packaging metadata, dependencies, and test config
├── README.md                            # Project documentation
├── data/                                # Local input datasets (excluded from git via .gitignore)
│   ├── followupPrediction.csv
│   └── statusscores.csv
├── figures/                             # Generated SHAP beeswarm plots (Case 3 XGBoost)
├── src/
│   └── fup_prediction/
│       ├── __init__.py
│       ├── __main__.py                  # Entry point for `python -m fup_prediction`
│       ├── config.py                    # Constants and typed configuration dataclasses
│       ├── cli.py                       # Command-line interface (`predict`, `stats`, `all`)
│       ├── data/
│       │   ├── loader.py                # CSV loading, sentinel cleaning, cohort filtering
│       │   └── cohort.py                # Timepoint masking and binary/NDI target building
│       ├── features/
│       │   ├── ses.py                   # Dutch SCP Socio-Economic Status (SES) lookup
│       │   └── engineering.py           # Domain feature creation and feature-set assembly
│       ├── modeling/
│       │   ├── factory.py               # Estimator and BayesSearchCV search-space builders
│       │   ├── preprocessing.py         # Leak-free fold imputation and optional scaling
│       │   ├── thresholding.py          # Leak-free OOF threshold tuning (balanced accuracy)
│       │   └── cv.py                    # Nested stratified cross-validation engine
│       ├── evaluation/
│       │   ├── metrics.py               # Binary metrics and cross-fold aggregation
│       │   └── explainability.py        # TreeSHAP accumulation and beeswarm plot export
│       ├── analysis/
│       │   ├── cohort_stats.py          # NICU survival and follow-up rate summaries
│       │   └── table1.py                # Table 1 comparisons (Mann-Whitney U, Chi-square)
│       └── pipelines/
│           ├── prediction.py            # Multi-case, multi-timepoint experiment runner
│           └── statistics.py            # Cohort overview and Table 1 reporting pipeline
└── tests/                               # Unit and regression tests (separate from src/)
    ├── test_data_loader.py
    ├── test_features.py
    ├── test_metrics_and_thresholding.py
    ├── test_modeling.py
    ├── test_analysis.py
    └── test_regression.py
```

## Installation

Using the project conda environment (e.g., `xgb`), install the package in editable mode or set `PYTHONPATH=src`:

```bash
pip install -e . --no-build-isolation --no-deps
```

## Usage

Run via the module CLI (`python -m fup_prediction`) or installed script (`fup-prediction`):

```bash
# Run cohort overview and Table 1 baseline statistical comparisons
python -m fup_prediction stats

# Run all three prediction comparison cases (2y, 5y, 8y) and export SHAP plots
python -m fup_prediction predict

# Run both Table 1 statistics and prediction experiments
python -m fup_prediction all
```

### Common CLI Options

- `--followup-csv PATH`: Path to `followupPrediction.csv` (default: `data/followupPrediction.csv`).
- `--statusscores-csv PATH`: Path to `statusscores.csv` (default: `data/statusscores.csv`).
- `--figures-dir PATH`: Output directory for SHAP beeswarm figures (default: `figures`).
- `--kfolds INT`: Number of outer stratified CV folds (default: `5`).
- `--n-iter INT`: Number of `BayesSearchCV` iterations per fold/task (default: `20`).
- `--no-shap-plots`: Disable writing SHAP PNG files during `predict` / `all`.

## Running Tests

Tests are kept strictly separate from production code in `tests/` and run with Python's standard `unittest` runner (as well as `pytest`):

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```
