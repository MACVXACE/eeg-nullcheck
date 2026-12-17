"""P4 — Time-only probe: within-run trial order (SPEC §4.1, NC-02, NC-12). LOCKED at Gate 2.

Sub-test A: trial position (index in run, normalized position) -> label, DecisionTree(max_depth=3),
leave-one-run-out per subject; statistic = median over subjects.
Sub-test B: within-run lag-1 label agreement vs its within-run-shuffle expectation.
No EEG is used. File or subject order is never treated as time.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import NDArray
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.tree import DecisionTreeClassifier

from eeg_nullcheck.core import verdicts
from eeg_nullcheck.core.stats import derive_int_seed, lag1_agreement, make_rng, p_value, permute_labels_within_run
from eeg_nullcheck.probes.context import AuditContext
from eeg_nullcheck.probes.result import ProbeResult
from eeg_nullcheck.probes.scoring import count_table, score


def _position_features(meta_idx: NDArray[Any], run: NDArray[Any]) -> NDArray[np.float64]:
    pos = meta_idx.astype(np.float64)
    norm = np.zeros_like(pos)
    for r in np.unique(run):
        m = run == r
        n = m.sum()
        norm[m] = pos[m] / max(1, n - 1)
    return np.column_stack([pos, norm])


def _subtest_a(y: NDArray[Any], groups: list[tuple[NDArray[np.int64], NDArray[np.float64], NDArray[Any], int]],
               classes: list[Any]) -> float:
    """Median over subjects of leave-one-run-out balanced accuracy from position features."""
    scores = []
    for idx, feats, runs, seed in groups:
        pred = np.empty(len(idx), dtype=object)
        for tr, te in LeaveOneGroupOut().split(feats, groups=runs):
            tree = DecisionTreeClassifier(max_depth=3, random_state=seed).fit(feats[tr], y[idx][tr])
            pred[te] = tree.predict(feats[te])
        one = np.full(len(idx), "s", dtype=object)
        scores.append(score(count_table(y[idx], pred, np.ones(len(idx), bool), one, classes), "pooled"))
    return float(np.median(scores))


def _null_one(k: int, seed: int, y: NDArray[Any], run_key: NDArray[Any], order: NDArray[Any],
              groups: list[Any], classes: list[Any]) -> tuple[float, float]:
    y_perm = permute_labels_within_run(y, run_key, make_rng(seed, "P4", "perm", k))
    a = _subtest_a(y_perm, groups, classes) if groups else float("nan")
    return a, lag1_agreement(y_perm, run_key, order)


def run(ctx: AuditContext) -> ProbeResult:
    t0 = time.perf_counter()
    if ctx.label_scope == "subject":
        return ProbeResult("P4", verdicts.p4(None, ctx.chance, None, None, None, None,
                                             "subject-level static label"), runtime_s=time.perf_counter() - t0)
    m = ctx.ds.meta
    if "trial_index_in_run" not in m.columns or (m["trial_index_in_run"] < 0).any():
        return ProbeResult("P4", verdicts.skipped("trial order unknown"), runtime_s=time.perf_counter() - t0)
    y, run_key, subj = ctx.y, ctx.run_key, ctx.subject
    order = m["trial_index_in_run"].to_numpy()
    groups, excluded = [], []
    for s in np.unique(subj):
        idx = np.flatnonzero(subj == s).astype(np.int64)
        if len(np.unique(run_key[idx])) < 2:
            excluded.append(str(s))
            continue
        groups.append((idx, _position_features(order[idx], run_key[idx]), run_key[idx],
                       derive_int_seed(ctx.seed, "P4", str(s))))
    classes = list(ctx.classes)
    a_obs = _subtest_a(y, groups, classes) if groups else None
    lag_obs = lag1_agreement(y, run_key, order)
    null = Parallel(n_jobs=ctx.engine.n_jobs)(
        delayed(_null_one)(k, ctx.seed, y, run_key, order, groups, classes) for k in range(ctx.n_perm_cheap))
    null_a = np.array([n[0] for n in null])
    null_lag = np.array([n[1] for n in null])
    p_a = p_value(null_a, a_obs) if a_obs is not None else None
    p_lag = p_value(null_lag, lag_obs)
    lag_expected = float(np.mean(null_lag))
    v = verdicts.p4(a_obs, ctx.chance, p_a, lag_obs, lag_expected, p_lag)
    return ProbeResult(
        "P4", v,
        metrics={"position_score": a_obs, "position_p": p_a, "lag1_agreement": lag_obs,
                 "lag1_expected": lag_expected, "lag1_p": p_lag,
                 "subjects_used": len(groups), "subjects_excluded_lt2_runs": excluded,
                 "lag1_null": null_lag.tolist()},
        null=null_a.tolist() if a_obs is not None else [],
        runtime_s=time.perf_counter() - t0,
    )
