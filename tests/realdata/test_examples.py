"""examples/from_epochs.py and examples/from_arrays.py on real BNCI2014_001 subject 1 (SPEC §9/§11).

Each example's data loader must give the same container as the verified MOABB builder, and its script must run
end to end (P1 + P4: no estimator fits) and write a valid JSON + HTML report.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import eeg_nullcheck as nc
from eeg_nullcheck.report.json import validate

ROOT = Path(__file__).resolve().parents[2]


def load(name):
    spec = importlib.util.spec_from_file_location(f"example_{name}", ROOT / "examples" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def same(got, ref):
    assert np.array_equal(got.eeg, ref.eeg) and np.array_equal(got.aux["eog"], ref.aux["eog"])
    assert np.array_equal(got.eeg_pre, ref.eeg_pre, equal_nan=True)
    assert np.array_equal(np.asarray(got.y).astype(str), np.asarray(ref.y).astype(str))
    for col in ("subject", "session", "run", "trial_index_in_run"):
        assert np.array_equal(got.meta[col].astype(str).to_numpy(), ref.meta[col].astype(str).to_numpy()), col


def test_from_epochs_example_matches_builder(bnci_s1):
    ep = load("from_epochs").bnci_epochs(1)
    same(nc.from_epochs(ep, subject="subject", session="session", run="run", task_window=(0.5, 2.5),
                        line_freq=50.0), bnci_s1)


def test_from_arrays_example_matches_builder(bnci_s1):
    same(nc.from_arrays(**load("from_arrays").bnci_arrays(1), line_freq=50.0), bnci_s1)


@pytest.mark.parametrize("name", ["from_epochs", "from_arrays"])
def test_example_script_runs(name, bnci_s1, tmp_path):
    out = tmp_path / name
    proc = subprocess.run([sys.executable, str(ROOT / "examples" / f"{name}.py"), "--probes", "P1", "P4",
                           "--out", str(out)], cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr[-2000:]
    report = json.loads((out / "nullcheck-report.json").read_text())
    validate(report)
    assert set(report["probes"]) >= {"P1", "P4"}
    assert (out / "nullcheck-report.html").stat().st_size > 0
