"""Cohort survival and outpatient follow-up completion summary."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from fup_prediction.config import DEFAULT_TIMEPOINTS, TimepointConfig
from fup_prediction.data.cohort import compute_complete_followup_mask


@dataclass(frozen=True)
class CohortSummary:
    """Summary counts and percentages for NICU admission and follow-up rates."""

    n_admitted: int
    n_died: int
    pct_died: float
    n_eligible: int
    followup_counts: dict[str, int]
    n_with_followup: int
    n_without_followup: int

    def followup_rate(self, timepoint_name: str) -> float:
        """Return follow-up percentage among eligible survivors."""
        if self.n_eligible == 0:
            return 0.0
        return self.followup_counts[timepoint_name] / self.n_eligible * 100.0

    @property
    def pct_with_followup(self) -> float:
        """Return percentage of eligible survivors with >= 1 follow-up visit."""
        if self.n_eligible == 0:
            return 0.0
        return self.n_with_followup / self.n_eligible * 100.0

    @property
    def pct_without_followup(self) -> float:
        """Return percentage of eligible survivors lost to follow-up."""
        if self.n_eligible == 0:
            return 0.0
        return self.n_without_followup / self.n_eligible * 100.0


def summarize_cohort_followup(
    cohort: pd.DataFrame,
    timepoints: Sequence[TimepointConfig] = DEFAULT_TIMEPOINTS,
) -> tuple[CohortSummary, pd.DataFrame, pd.Series]:
    """Compute survival and multi-year follow-up completion counts.

    Args:
        cohort: Eligible NICU cohort DataFrame.
        timepoints: Ordered follow-up timepoint definitions.

    Returns:
        Tuple of ``(summary, survivors_df, any_followup_mask)``.
    """
    n_admitted = len(cohort)
    n_died = int((cohort["Died"] == 1).sum())
    pct_died = (n_died / n_admitted * 100.0) if n_admitted > 0 else 0.0
    n_eligible = int((cohort["Died"] == 0).sum())

    survivors = cohort.loc[cohort["Died"] == 0].copy()

    any_followup = pd.Series(False, index=survivors.index, dtype=bool)
    followup_counts: dict[str, int] = {}
    for tp in timepoints:
        tp_mask = compute_complete_followup_mask(survivors, tp)
        followup_counts[tp.name] = int(tp_mask.sum())
        any_followup |= tp_mask

    n_with = int(any_followup.sum())
    n_without = int((~any_followup).sum())

    summary = CohortSummary(
        n_admitted=n_admitted,
        n_died=n_died,
        pct_died=pct_died,
        n_eligible=n_eligible,
        followup_counts=followup_counts,
        n_with_followup=n_with,
        n_without_followup=n_without,
    )
    return summary, survivors, any_followup
