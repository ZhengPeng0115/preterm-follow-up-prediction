"""SHAP TreeExplainer accumulation and beeswarm plot generation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import shap


class ShapAccumulator:
    """Collect out-of-fold TreeSHAP explanations and save beeswarm figures."""

    def __init__(self, tasks: Sequence[str]) -> None:
        """Initialize empty SHAP storage for each prediction task.

        Args:
            tasks: Prediction task names to track.
        """
        self._values: dict[str, list[np.ndarray]] = {t: [] for t in tasks}
        self._base_values: dict[str, list[np.ndarray]] = {t: [] for t in tasks}
        self._data: dict[str, list[np.ndarray]] = {t: [] for t in tasks}

    def add_fold(
        self,
        task: str,
        model: Any,
        x_test: np.ndarray,
    ) -> None:
        """Compute and append TreeSHAP values for a single outer CV fold.

        Args:
            task: Target task name.
            model: Fitted tree-based estimator supported by ``TreeExplainer``.
            x_test: Preprocessed test feature matrix for the outer fold.
        """
        explainer = shap.TreeExplainer(model)
        explanation = explainer(x_test)
        self._values[task].append(explanation.values)
        self._base_values[task].append(explanation.base_values)
        self._data[task].append(explanation.data)

    def build_explanation(
        self,
        task: str,
        feature_names: Sequence[str],
    ) -> shap.Explanation:
        """Concatenate accumulated fold SHAP arrays into a single Explanation.

        Args:
            task: Target task name.
            feature_names: Ordered feature names matching model input columns.

        Returns:
            Combined :class:`shap.Explanation` across all folds.
        """
        return shap.Explanation(
            values=np.concatenate(self._values[task], axis=0),
            base_values=np.concatenate(self._base_values[task], axis=0),
            data=np.concatenate(self._data[task], axis=0),
            feature_names=list(feature_names),
        )

    def save_beeswarm_plots(
        self,
        tasks: Sequence[str],
        feature_names: Sequence[str],
        desc: str,
        figures_dir: str | Path,
        max_display: int = 15,
        dpi: int = 400,
    ) -> list[Path]:
        """Generate and save SHAP beeswarm plots for all accumulated tasks.

        Args:
            tasks: Target task names to plot.
            feature_names: Ordered feature names matching model input columns.
            desc: Experiment descriptor used in plot titles and filenames.
            figures_dir: Output directory for PNG figures.
            max_display: Maximum number of features displayed in beeswarm plot.
            dpi: Output image resolution in dots per inch.

        Returns:
            List of saved PNG file paths.
        """
        output_dir = Path(figures_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        saved_paths: list[Path] = []

        for task in tasks:
            if not self._values[task]:
                continue
            combined = self.build_explanation(task, feature_names)
            plt.figure(figsize=(10, 6))
            shap.plots.beeswarm(combined, max_display=max_display, show=False)
            plt.title(f"SHAP Feature Importance of {task} in {desc}")
            out_path = output_dir / f"Feature_importance_{desc}_{task}.png"
            plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
            plt.close()
            saved_paths.append(out_path)

        return saved_paths
