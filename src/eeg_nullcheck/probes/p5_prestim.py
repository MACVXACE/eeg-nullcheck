"""P5 — Pre-stimulus probe (SPEC §4.1, §3.3). LOCKED at Gate 2.

The user's estimator (cloned) is trained and tested on the cue + [-1.5, -0.2] s windows only, under
the user split, restricted to epochs with a valid pre-window. Invalid windows (NaN) are never read.
"""

from __future__ import annotations

import time

import numpy as np

from eeg_nullcheck.config import locked
from eeg_nullcheck.core import verdicts
from eeg_nullcheck.core.splits import Fold
from eeg_nullcheck.core.stats import p_value
from eeg_nullcheck.probes.context import AuditContext
from eeg_nullcheck.probes.result import ProbeResult
from eeg_nullcheck.probes.scoring import count_table, score


def run(ctx: AuditContext) -> ProbeResult:
    t0 = time.perf_counter()
    ds = ctx.ds
    if ds.eeg_pre is None or ds.pre_valid is None:
        return ProbeResult("P5", verdicts.skipped("no pre-cue windows (no cue onsets)"),
                           runtime_s=time.perf_counter() - t0)
    frac = float(ds.pre_valid.mean())
    min_frac = float(locked()["signal"]["pre_valid_min_fraction"])
    if frac < min_frac:
        return ProbeResult("P5", verdicts.skipped(f"only {100 * frac:.1f}% of epochs have a valid pre-window "
                                                  f"(< {100 * min_frac:.0f}%)"), runtime_s=time.perf_counter() - t0)
    rows = np.flatnonzero(ds.pre_valid).astype(np.int64)
    local = np.full(ds.n_epochs, -1, dtype=np.int64)
    local[rows] = np.arange(len(rows))
    folds = []
    for f in ctx.user_folds:
        tr, te = local[f.train], local[f.test]
        folds.append(Fold(tr[tr >= 0], te[te >= 0], f.unit, f.name))
    X = ds.eeg_pre[rows]
    y = ctx.y[rows]
    try:
        feats, tail = ctx.engine.prepare(X, ctx.estimator, folds, "P5")
        preds = ctx.engine.predict(feats, tail, y, len(rows), "P5")
    except Exception as exc:  # the user's estimator may not accept 1.3 s windows: report, don't hide
        return ProbeResult("P5", verdicts.skipped(f"estimator raised {type(exc).__name__} on pre-cue windows: {exc}"),
                           runtime_s=time.perf_counter() - t0)
    subj = ctx.subject[rows]
    observed = score(count_table(y, preds.pred, preds.tested, subj, list(ctx.classes)), ctx.fit_scope)
    null, n_warn_null = ctx.engine.permutation_null(feats, tail, len(rows), ctx.permuter(y, rows), ctx.scorer(rows),
                                                    ctx.n_perm_estimator, "P5")
    p = p_value(null, observed)
    v = verdicts.p5(observed, ctx.headline, ctx.chance, p)
    provenance = ds.provenance.get("builder", "user")
    return ProbeResult(
        "P5", v,
        metrics={"score": observed, "p": p, "headline": ctx.headline, "window_s": locked()["signal"]["pre_window_s"],
                 "n_valid": len(rows), "pre_valid_fraction": frac,
                 "processing": "NullCheck epoch-local (unfiltered raw sliced by sample index)"
                 if provenance in ("moabb", "bids") else "user-supplied epochs (filtering history unverified)"},
        null=null.tolist(), n_convergence_warnings=preds.n_convergence_warnings + n_warn_null,
        runtime_s=time.perf_counter() - t0,
    )
