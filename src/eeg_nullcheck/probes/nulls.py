"""Picklable permutation and scoring callables (SPEC §3.4). LOCKED at Gate 2.

Permutations use only the locked core schemes: subject-level for subject-level labels, within-run
for trial-level labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from eeg_nullcheck.core.stats import permute_labels_by_subject, permute_labels_within_run
from eeg_nullcheck.probes.engine import Predictions
from eeg_nullcheck.probes.scoring import FitScope, count_table, score


@dataclass(frozen=True)
class Permuter:
    y: NDArray[Any]
    groups: NDArray[Any]         # subject (label_scope='subject') or run_key (label_scope='trial')
    label_scope: str

    def __call__(self, rng: np.random.Generator) -> NDArray[Any]:
        if self.label_scope == "subject":
            return permute_labels_by_subject(self.y, self.groups, rng)
        return permute_labels_within_run(self.y, self.groups, rng)


@dataclass(frozen=True)
class Scorer:
    subject: NDArray[Any]
    classes: tuple[Any, ...]
    fit_scope: FitScope

    def __call__(self, y_true: NDArray[Any], preds: Predictions) -> float:
        return score(count_table(y_true, preds.pred, preds.tested, self.subject, list(self.classes)),
                     self.fit_scope)
