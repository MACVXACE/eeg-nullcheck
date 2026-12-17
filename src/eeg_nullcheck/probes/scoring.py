"""Score aggregation and subject-level bootstrap statistics (SPEC §3.4). LOCKED at Gate 2.

Balanced accuracy is computed from per-subject, per-class (correct, total) counts, so a
bootstrap resample of subjects only sums count tables. That is exactly sklearn's
balanced_accuracy_score on the concatenated predictions (unit-tested).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

FitScope = Literal["pooled", "per-subject"]


@dataclass(frozen=True)
class CountTable:
    """Per-subject confusion summary over the epochs that received a prediction."""

    subjects: NDArray[Any]          # unique subjects, sorted
    classes: list[Any]
    correct: NDArray[np.float64]    # (n_subjects, n_classes)
    total: NDArray[np.float64]      # (n_subjects, n_classes)


def count_table(y_true: NDArray[Any], y_pred: NDArray[Any], tested: NDArray[np.bool_],
                subject: NDArray[Any], classes: list[Any]) -> CountTable:
    subjects = np.unique(subject)
    s_idx = np.searchsorted(subjects, subject)
    cls = np.asarray(classes)
    order = np.argsort(cls)
    t = np.flatnonzero(tested)
    c_idx = order[np.searchsorted(cls[order], y_true[t])]
    if not np.array_equal(cls[c_idx], y_true[t]):
        raise ValueError("y_true contains a label outside `classes`")
    correct = np.zeros((len(subjects), len(classes)))
    total = np.zeros((len(subjects), len(classes)))
    np.add.at(total, (s_idx[t], c_idx), 1.0)
    np.add.at(correct, (s_idx[t], c_idx), (y_pred[t] == y_true[t]).astype(np.float64))
    return CountTable(subjects, list(classes), correct, total)


def _ba(correct: NDArray[np.float64], total: NDArray[np.float64]) -> float:
    """Balanced accuracy from summed counts; classes with zero support are excluded (as sklearn)."""
    keep = total > 0
    return float(np.mean(correct[keep] / total[keep])) if keep.any() else float("nan")


def score(table: CountTable, fit_scope: FitScope, rows: NDArray[np.int64] | None = None) -> float:
    """Pooled: one balanced accuracy over all tested epochs of the chosen subjects.
    Per-subject: median of per-subject balanced accuracies. `rows` indexes table.subjects
    (duplicates allowed, for the bootstrap)."""
    r = np.arange(len(table.subjects)) if rows is None else rows
    if fit_scope == "pooled":
        return _ba(table.correct[r].sum(axis=0), table.total[r].sum(axis=0))
    per = np.array([_ba(table.correct[i], table.total[i]) for i in r])
    per = per[~np.isnan(per)]
    return float(np.median(per)) if per.size else float("nan")


def per_subject_scores(table: CountTable) -> dict[str, float]:
    return {str(s): _ba(table.correct[i], table.total[i]) for i, s in enumerate(table.subjects)}


def rows_for(table: CountTable, chosen: NDArray[Any]) -> NDArray[np.int64]:
    """Map a resampled subject array (from core.stats.subject_bootstrap) to table rows."""
    return np.searchsorted(table.subjects, chosen).astype(np.int64)
