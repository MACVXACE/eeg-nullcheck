"""Gate-1 timing on real data (SPEC §12 Day 2): build times, single-fit times, permutation projections.

Pre-registration: this script records NO accuracy or score of any kind. Thresholds lock at Gate 1
before any decoding result on the demo datasets is seen (docs/THRESHOLDS.md).

Writes docs/gate1_timing.json. Usage:
  python scripts/gate1_timing.py [--ds004504 ~/data/ds004504] [--skip-bids]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

from eeg_nullcheck.builders import build_bids, build_moabb
from eeg_nullcheck.config import locked
from eeg_nullcheck.core import splits
from eeg_nullcheck.pipelines import DEFAULTS

REPO = Path(__file__).resolve().parents[1]
MANIFEST = Path(os.environ.get("NULLCHECK_MANIFEST", REPO / "data" / "MANIFEST.sha256"))


def timed(fn: Any) -> tuple[Any, float]:
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def fit_costs(ds: Any, fold: splits.Fold, seed: int, n_classes_id: int | None = None) -> dict[str, Any]:
    """Full fit+predict time per default estimator, plus classifier-only refit on cached features."""
    out: dict[str, Any] = {}
    for name, make in DEFAULTS.items():
        est = make(seed)
        (_, t_full) = timed(lambda est=est: est.fit(ds.eeg[fold.train], ds.y[fold.train]))
        (_, t_pred) = timed(lambda est=est: est.predict(ds.eeg[fold.test]))  # predictions are discarded
        prefix = clone(est[:-1]).fit(ds.eeg[fold.train])
        feats = prefix.transform(ds.eeg[fold.train])
        lr = clone(est[-1])
        (_, t_lr) = timed(lambda lr=lr, feats=feats: lr.fit(feats, ds.y[fold.train]))
        out[name] = {"t_full_fit_s": t_full + t_pred, "t_lr_refit_s": t_lr,
                     "n_train": len(fold.train), "n_features": int(feats.shape[1])}
        if n_classes_id is not None and name == "psd-lr":
            cfg = locked()["estimators"]["lr"]
            idm = LogisticRegression(solver=cfg["solver"], C=cfg["C"], max_iter=cfg["max_iter"])
            subj = ds.meta["subject"].to_numpy()[fold.train]
            (_, t_id) = timed(lambda idm=idm, feats=feats, subj=subj: idm.fit(feats, subj))
            out[name]["t_identity_fit_s"] = t_id
            out[name]["n_identity_classes"] = n_classes_id
    return out


def project_per_subject(c: dict[str, Any], n_subj: int, n_perm: int, k: int, p6_families: int) -> float:
    ts, psd = c["ts-lr"], c["psd-lr"]
    per = (k * ts["t_full_fit_s"] + ts["t_full_fit_s"]                      # headline + honest
           + k * ts["t_full_fit_s"] + n_perm * k * ts["t_lr_refit_s"]          # P5 (cached prefix)
           + p6_families * (k * psd["t_full_fit_s"] + n_perm * k * psd["t_lr_refit_s"]))
    return float(n_subj * per)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds004504", default="~/data/ds004504")
    ap.add_argument("--skip-bids", action="store_true")
    args = ap.parse_args()
    cfg = locked()
    seed, n_perm, k = int(cfg["seed"]), int(cfg["stats"]["n_perm_estimator"]), int(cfg["splits"]["naive_n_splits"])
    report: dict[str, Any] = {"machine": platform.platform(), "python": platform.python_version()}

    bnci, t = timed(lambda: build_moabb("BNCI2014_001", list(range(1, 10)), manifest=MANIFEST))
    report["bnci_build_s_9subj"] = t
    report["bnci_summary"] = bnci.summary()
    sub = bnci.subset(np.flatnonzero(bnci.meta["subject"].to_numpy() == 1))
    fold = splits.honest_split(sub.meta, sub.y, "cross-session", seed)[0]
    report["bnci_s1_cross_session"] = fit_costs(sub, fold, seed)
    report["bnci_projected_s"] = project_per_subject(report["bnci_s1_cross_session"], 9, n_perm, k, 2)

    lee, t = timed(lambda: build_moabb("Lee2019_MI", [1], manifest=MANIFEST))
    report["lee_build_s_1subj"] = t
    report["lee_summary"] = lee.summary()
    fold = splits.honest_split(lee.meta, lee.y, "cross-session", seed)[0]
    report["lee_s1_cross_session"] = fit_costs(lee, fold, seed)
    report["lee_projected_s_10subj"] = project_per_subject(report["lee_s1_cross_session"], 10, n_perm, k, 2) \
        + 9 * report["lee_build_s_1subj"]

    if not args.skip_bids:
        root = Path(args.ds004504).expanduser()
        ds, t = timed(lambda: build_bids(root, "eyesclosed", "Group", ["A", "C"]))
        report["ds004504_build_s"] = t
        report["ds004504_summary"] = ds.summary()
        report["ds004504_eeg_gb"] = ds.eeg.nbytes / 1e9
        n_sub = int(ds.meta["subject"].nunique())
        naive = splits.naive_split(ds.meta, ds.y, "pooled", seed)[0]
        honest = splits.honest_split(ds.meta, ds.y, "cross-subject", seed)[0]
        report["ds004504_naive_fold0"] = fit_costs(ds, naive, seed, n_classes_id=n_sub)
        report["ds004504_honest_fold0"] = fit_costs(ds, honest, seed)
        c = report["ds004504_naive_fold0"]
        report["ds004504_projected_s"] = float(
            2 * k * c["ts-lr"]["t_full_fit_s"]                                  # headline + honest
            + k * c["psd-lr"]["t_identity_fit_s"]                                # P3 identity (lookup perms are cheap)
            + k * c["psd-lr"]["t_full_fit_s"] + n_perm * k * c["psd-lr"]["t_lr_refit_s"])  # P6 eeg_high

    out = REPO / "docs" / "gate1_timing.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k_: v for k_, v in report.items() if "projected" in k_ or "build" in k_}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
