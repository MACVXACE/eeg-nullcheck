"""Shared state for one audit run (built by probes.audit). LOCKED at Gate 2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from eeg_nullcheck.container import AuditDataset
from eeg_nullcheck.core.splits import Fold
from eeg_nullcheck.core.stats import make_rng, subject_bootstrap
from eeg_nullcheck.probes.engine import Engine, Predictions
from eeg_nullcheck.probes.nulls import Permuter, Scorer
from eeg_nullcheck.probes.scoring import CountTable, FitScope, count_table, rows_for, score


@dataclass
class AuditContext:
    ds: AuditDataset
    estimator: Any
    engine: Engine
    seed: int
    n_perm_estimator: int
    n_perm_cheap: int
    bootstrap_b: int
    ci: tuple[float, float]
    label_scope: str
    claim: str
    fit_scope: FitScope
    user_folds: list[Fold]
    honest_folds: list[Fold]
    user_split_name: str
    headline_preds: Predictions | None = None
    headline_table: CountTable | None = None
    headline: float = float("nan")
    headline_ci: tuple[float, float] = (float("nan"), float("nan"))

    @property
    def y(self) -> NDArray[Any]:
        return np.asarray(self.ds.y)

    @property
    def subject(self) -> NDArray[Any]:
        return np.asarray(self.ds.meta["subject"].astype(str).to_numpy())

    @property
    def run_key(self) -> NDArray[Any]:
        return self.ds.run_key

    @property
    def classes(self) -> tuple[Any, ...]:
        return tuple(self.ds.classes)

    @property
    def chance(self) -> float:
        return 1.0 / len(self.classes)

    def permuter(self, y: NDArray[Any] | None = None, rows: NDArray[np.int64] | None = None) -> Permuter:
        yy = self.y if y is None else y
        groups = self.subject if self.label_scope == "subject" else self.run_key
        if rows is not None:
            groups = groups[rows]
        return Permuter(yy, groups, self.label_scope)

    def scorer(self, rows: NDArray[np.int64] | None = None) -> Scorer:
        subj = self.subject if rows is None else self.subject[rows]
        return Scorer(subj, self.classes, self.fit_scope)

    def table(self, preds: Predictions, y: NDArray[Any] | None = None) -> CountTable:
        return count_table(self.y if y is None else y, preds.pred, preds.tested, self.subject, list(self.classes))

    def bootstrap_ci(self, table: CountTable, name: str) -> tuple[float, float]:
        def stat(chosen: NDArray[Any]) -> float:
            return score(table, self.fit_scope, rows_for(table, chosen))

        lo, hi, _ = subject_bootstrap(stat, table.subjects, make_rng(self.seed, "bootstrap", name),
                                      self.bootstrap_b, self.ci)
        return lo, hi
