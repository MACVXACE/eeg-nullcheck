"""Stage 0 controls of check_reliance with their numbers (docs/V3_ARCHITECTURE.md §4, NC-V3-001 M3).

    .venv/bin/python scripts/v3_stage0.py BNCI2014_001      # subjects 4-9; 1-3 were used to choose the taper and limit
    .venv/bin/python scripts/v3_stage0.py Lee2019_MI        # subjects 1-10; used for no choice at all

Writes results/v3/stage0/<dataset>.json. One decoder per frequency range, trained on the first session of all subjects,
tested on the second, on the EEG channels the two datasets share. The pass criteria are the ones of
tests/realdata/test_reliance_real.py. Exit code 1 if a control fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline

import eeg_nullcheck as nc
from eeg_nullcheck import reliance
from eeg_nullcheck.builders import build_moabb
from eeg_nullcheck.pipelines import EpochBandpass

SUBJECTS = {"BNCI2014_001": range(4, 10), "Lee2019_MI": range(1, 11)}
SHARED = ["FC3", "FC1", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4",
          "P1", "Pz", "P2", "POz"]
OUT = Path("results/v3/stage0")
MANIFEST = Path("data/MANIFEST.sha256")


def load(name: str) -> tuple[nc.Windows, np.ndarray[Any, Any]]:
    """One subject at a time, so that only the shared channels stay in memory."""
    parts, signals = [], []
    for s in SUBJECTS[name]:
        ds = build_moabb(name, [s], manifest=MANIFEST, with_pre=False)
        signals.append(ds.eeg[:, [ds.ch_names.index(c) for c in SHARED]])
        parts.append(ds.meta.assign(y=np.asarray(ds.y)))
    m = pd.concat(parts, ignore_index=True)
    recording = m["subject"].astype(str) + "/" + m["session"] + "/" + m["run"]
    return nc.Windows.from_columns(y=m["y"], subject=m["subject"], session=m["session"], run=m["run"],
                                   recording=recording), np.concatenate(signals)


def main(name: str) -> int:
    w, X = load(name)
    session = w.table["session"].to_numpy()
    test = np.flatnonzero(session == session.max())
    train = np.setdiff1d(np.arange(len(w)), test)

    def decoder(lo: float, hi: float) -> Any:
        return make_pipeline(EpochBandpass(lo, hi), Covariances("oas"), TangentSpace(),
                             LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(X[train], w.y[train])

    def check(model: Any, *bands: nc.Band) -> dict[str, Any]:
        report = nc.check_reliance(model.predict, X[test], w, test=test, sfreq=250, nuisances=bands)
        print(report, flush=True)
        return {"whole": next(f.values for f in report.findings if f.code == "W1"),
                "bands": {f.values["component"]: f.values for f in report.findings if f.code == "R1"},
                "not_checked": report.not_checked}

    def silent(v: dict[str, Any]) -> bool:
        return v["detected"] is False and abs(v["drop"]) < 0.01

    broad = decoder(1, 40)
    out = {"1-40 Hz decoder": check(broad, nc.Band(65, 95)),
           "8-30 Hz decoder": check(decoder(8, 30), nc.Band(8, 30), nc.Band(65, 95)),
           "50-95 Hz decoder": check(decoder(50, 95), nc.Band(45, 100), nc.Band(8, 30))}
    high = out["50-95 Hz decoder"]
    passed: dict[str, bool | str] = {
        "1-40 Hz decoder ignores 65-95 Hz": silent(out["1-40 Hz decoder"]["bands"]["65-95 Hz"]),
        "8-30 Hz decoder falls with 8-30 Hz": out["8-30 Hz decoder"]["bands"]["8-30 Hz"]["share"] >= 0.8,
        "8-30 Hz decoder ignores 65-95 Hz": silent(out["8-30 Hz decoder"]["bands"]["65-95 Hz"]),
        "50-95 Hz decoder falls with 45-100 Hz":
            high["bands"]["45-100 Hz"]["share"] >= 0.8 if high["bands"] else "not informative: no usable signal",
        "50-95 Hz decoder ignores 8-30 Hz":
            silent(high["bands"]["8-30 Hz"]) if high["bands"] else "not informative: no usable signal"}

    band, freqs = nc.Band(65, 95), np.fft.rfftfreq(X.shape[-1], 1 / 250)
    plain = np.fft.irfft(np.fft.rfft(X[test]) * ((freqs >= band.lo) & (freqs <= band.hi)), n=X.shape[-1])
    donor, base = reliance._donors(w.table["recording"].factorize()[0][test], 0), broad.predict(X[test])
    edge = {k: float(np.mean(broad.predict(X[test] - b + b[donor]) != base))
            for k, b in (("shipped", band.extract(X[test], 250)), ("plain FFT", plain))}
    passed["plain FFT split changes 3x more predictions"] = edge["plain FFT"] > 3 * edge["shipped"]

    doc = {"dataset": name, "subjects": list(SUBJECTS[name]), "channels": SHARED, "n_test": len(test),
           "eeg_nullcheck_version": nc.__version__, "taper": reliance.TAPER, "max_collateral": reliance.MAX_COLLATERAL,
           "swaps": reliance.SWAPS, "controls": out, "window_edge_share_of_predictions_changed": edge, "passed": passed}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps({"edge": edge, "passed": passed}, indent=2))
    return int(any(v is False for v in passed.values()))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
