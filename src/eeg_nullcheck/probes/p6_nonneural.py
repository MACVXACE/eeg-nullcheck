"""P6 — Non-neural shortcut sensitivity (SPEC §4.1, NC-13). LOCKED at Gate 2.

Can EOG, EMG, or 40-100 Hz EEG power alone (line bands excluded) predict the labels under the user
split, and does it rival the EEG decoder? Card wording follows the SPEC §1 non-claim.
"""

from __future__ import annotations

import time
from typing import Any

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eeg_nullcheck.config import locked
from eeg_nullcheck.core import verdicts
from eeg_nullcheck.core.stats import p_value
from eeg_nullcheck.dsp import line_exclusions
from eeg_nullcheck.pipelines import LogPSD, make_lr
from eeg_nullcheck.probes.context import AuditContext
from eeg_nullcheck.probes.result import ProbeResult
from eeg_nullcheck.probes.scoring import score


def run(ctx: AuditContext) -> ProbeResult:
    t0 = time.perf_counter()
    cfg = locked()["p6"]
    excl = tuple(line_exclusions(ctx.ds.line_freq))
    families: list[tuple[str, Any, tuple[float, float]]] = []
    for kind in ("eog", "emg"):
        if kind in ctx.ds.aux:
            families.append((kind, ctx.ds.aux[kind], tuple(cfg["aux_band_hz"])))
    families.append(("eeg_high", ctx.ds.eeg, tuple(cfg["eeg_high_band_hz"])))
    per_family: dict[str, Any] = {}
    fam_verdicts = []
    n_warn = 0
    for name, X, (lo, hi) in families:
        est = make_pipeline(LogPSD(float(lo), float(hi), excl), StandardScaler(), make_lr(ctx.seed))
        feats, tail = ctx.engine.prepare(X, est, ctx.user_folds, f"P6/{name}")
        preds = ctx.engine.predict(feats, tail, ctx.y, ctx.ds.n_epochs, f"P6/{name}")
        observed = score(ctx.table(preds), ctx.fit_scope)
        null, w = ctx.engine.permutation_null(feats, tail, ctx.ds.n_epochs, ctx.permuter(), ctx.scorer(),
                                              ctx.n_perm_estimator, f"P6/{name}")
        p = p_value(null, observed)
        v = verdicts.p6_family(name, observed, ctx.headline, ctx.chance, p)
        fam_verdicts.append(v)
        per_family[name] = {"score": observed, "p": p, "state": v.state.value, "reason": v.reason,
                            "band_hz": [lo, hi], "excluded_line_bands": [list(e) for e in excl],
                            "null": null.tolist()}
        n_warn += preds.n_convergence_warnings + w
    overall = verdicts.worst(fam_verdicts)
    absent = [k for k in ("eog", "emg") if k not in ctx.ds.aux]
    return ProbeResult(
        "P6", overall, metrics={"families": per_family, "families_absent": absent, "headline": ctx.headline},
        n_convergence_warnings=n_warn, runtime_s=time.perf_counter() - t0,
    )
