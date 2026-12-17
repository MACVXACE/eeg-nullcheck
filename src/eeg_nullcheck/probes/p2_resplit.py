"""P2 — Honest re-split (SPEC §4.1). LOCKED at Gate 2."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from eeg_nullcheck.core import verdicts
from eeg_nullcheck.core.splits import same_membership
from eeg_nullcheck.core.stats import make_rng, subject_bootstrap
from eeg_nullcheck.probes.context import AuditContext
from eeg_nullcheck.probes.result import ProbeResult
from eeg_nullcheck.probes.scoring import per_subject_scores, rows_for, score


def run(ctx: AuditContext) -> ProbeResult:
    t0 = time.perf_counter()
    assert ctx.headline_table is not None
    feats, tail = ctx.engine.prepare(ctx.ds.eeg, ctx.estimator, ctx.honest_folds, "P2")
    preds = ctx.engine.predict(feats, tail, ctx.y, ctx.ds.n_epochs, "P2")
    table = ctx.table(preds)
    honest = score(table, ctx.fit_scope)
    honest_ci = ctx.bootstrap_ci(table, "P2/honest")
    user_table = ctx.headline_table

    def gap_stat(chosen: NDArray[Any]) -> float:
        return 100.0 * (score(user_table, ctx.fit_scope, rows_for(user_table, chosen))
                        - score(table, ctx.fit_scope, rows_for(table, chosen)))

    lo, hi, _ = subject_bootstrap(gap_stat, user_table.subjects, make_rng(ctx.seed, "bootstrap", "P2/gap"),
                                  ctx.bootstrap_b, ctx.ci)
    gap = 100.0 * (ctx.headline - honest)
    identical = same_membership(ctx.user_folds, ctx.honest_folds)
    v = verdicts.p2(gap, lo, identical)
    return ProbeResult(
        probe="P2", verdict=v,
        metrics={"headline": ctx.headline, "honest": honest, "honest_ci": list(honest_ci),
                 "gap_pp": gap, "gap_ci_pp": [lo, hi], "identical_split": identical,
                 "honest_split": f"{ctx.claim} ({len(ctx.honest_folds)} folds)",
                 "n_test_honest": int(np.sum(preds.tested)),
                 "per_subject_honest": per_subject_scores(table)},
        n_convergence_warnings=preds.n_convergence_warnings,
        runtime_s=time.perf_counter() - t0,
    )
