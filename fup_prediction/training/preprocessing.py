"""Leak-free fold-specific imputation and feature scaling."""

from __future__ import annotations

from collections.abc import Sequence, Set as AbstractSet

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def coerce_feature_frame(
    df: pd.DataFrame,
    features: Sequence[str],
) -> pd.DataFrame:
    """Extract ordered feature columns and coerce all entries to numeric.

    Args:
        df: Dataset containing ``features``.
        features: Ordered sequence of feature column names.

    Returns:
        Copy of ``df[features]`` with numeric dtypes (invalid values as NaN).
    """
    x_df = df[list(features)].copy()
    for col in features:
        x_df[col] = pd.to_numeric(x_df[col], errors="coerce")
    return x_df


class FoldPreprocessor:
    """Fit imputation and optional scaling exclusively on training folds.

    Applies median imputation to continuous features, mode imputation to
    categorical/nominal/ordinal features, and optional z-score standardization
    for linear models.
    """

    def __init__(
        self,
        features: Sequence[str],
        categorical_features: AbstractSet[str] = frozenset(),
        scale_features: bool = False,
    ) -> None:
        """Initialize preprocessor with feature type partitions.

        Args:
            features: Ordered feature column names.
            categorical_features: Set of column names treated as categorical.
            scale_features: Whether to apply ``StandardScaler`` after
                imputation.
        """
        self.features = list(features)
        self.cat_cols = [c for c in self.features if c in categorical_features]
        self.scale_cols = [
            c for c in self.features if c not in categorical_features
        ]
        self.scale_features = scale_features

        self._scale_imputer: SimpleImputer | None = None
        self._cat_imputer: SimpleImputer | None = None
        self._scaler: StandardScaler | None = None

    def fit_transform(self, x_train_df: pd.DataFrame) -> np.ndarray:
        """Fit imputers (and optional scaler) on training data and transform.

        Args:
            x_train_df: Numeric training DataFrame containing ``self.features``.

        Returns:
            Preprocessed training feature matrix as float64 ndarray.
        """
        df_train = x_train_df[self.features].copy()

        if self.scale_cols:
            self._scale_imputer = SimpleImputer(strategy="median")
            df_train[self.scale_cols] = self._scale_imputer.fit_transform(
                df_train[self.scale_cols]
            )

        if self.cat_cols:
            self._cat_imputer = SimpleImputer(strategy="most_frequent")
            df_train[self.cat_cols] = self._cat_imputer.fit_transform(
                df_train[self.cat_cols]
            )

        x_train = df_train.values.astype(float)
        if self.scale_features:
            self._scaler = StandardScaler()
            x_train = self._scaler.fit_transform(x_train)

        return x_train

    def transform(self, x_test_df: pd.DataFrame) -> np.ndarray:
        """Transform validation or test data using fitted training statistics.

        Args:
            x_test_df: Numeric test DataFrame containing ``self.features``.

        Returns:
            Preprocessed test feature matrix as float64 ndarray.
        """
        df_test = x_test_df[self.features].copy()

        if self.scale_cols and self._scale_imputer is not None:
            df_test[self.scale_cols] = self._scale_imputer.transform(
                df_test[self.scale_cols]
            )

        if self.cat_cols and self._cat_imputer is not None:
            df_test[self.cat_cols] = self._cat_imputer.transform(
                df_test[self.cat_cols]
            )

        x_test = df_test.values.astype(float)
        if self.scale_features and self._scaler is not None:
            x_test = self._scaler.transform(x_test)

        return x_test
