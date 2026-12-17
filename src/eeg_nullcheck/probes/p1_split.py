"""P1 — Split audit (SPEC §4.1). Static: no model is fitted. LOCKED at Gate 2."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from eeg_nullcheck.core import verdicts
from eeg_nullcheck.probes.context import AuditContext
from eeg_nullcheck.probes.result import ProbeResult

REQUIRED_UNIT = {"cross-subject": "subject", "cross-session": "session", "within-session": "run"}


def run(ctx: AuditContext) -> ProbeResult:
    t0 = time.perf_counter()
    m = ctx.ds.meta
    subj = m["subject"].astype(str).to_numpy()
    keys = {
        "subject": subj,
        "session": subj + "/" + m["session"].astype(str).to_numpy(),
        "run": ctx.run_key.astype(str),
    }
    shared: dict[str, set[str]] = {k: set() for k in keys}
    per_fold: list[dict[str, Any]] = []
    for f in ctx.user_folds:
        row: dict[str, Any] = {"fold": f.name, "n_train": len(f.train), "n_test": len(f.test)}
        for level, arr in keys.items():
            inter = set(np.unique(arr[f.train]).tolist()) & set(np.unique(arr[f.test]).tolist())
            shared[level] |= inter
            row[f"shared_{level}s"] = len(inter)
        per_fold.append(row)
    required = REQUIRED_UNIT[ctx.claim]
    v = verdicts.p1(len(shared[required]), required)
    return ProbeResult(
        probe="P1", verdict=v,
        metrics={"required_unit": required, "claim": ctx.claim,
                 "shared_units": {k: len(s) for k, s in shared.items()},
                 "folds_sharing_required_unit": int(sum(r[f"shared_{required}s"] > 0 for r in per_fold)),
                 "n_folds": len(per_fold), "per_fold": per_fold},
        runtime_s=time.perf_counter() - t0,
    )
