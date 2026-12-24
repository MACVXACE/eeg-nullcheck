"""Both PyTorch examples end to end on real BNCI2014_001 recordings (NC-V3-001 M4). Outside `.venv`, which has no torch:

    .venv-torch/bin/python -m pytest -q tests_torch
"""

import sys
from pathlib import Path

import mne
import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score

import eeg_nullcheck as nc
from eeg_nullcheck.builders._common import call_offline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import braindecode_audit
import openeegbench_audit


def codes(report):
    return {f.code for f in report.findings}


def test_windows_are_the_four_seconds_after_the_cue():
    dataset = braindecode_audit.load([1])
    w = nc.Windows.from_braindecode(dataset, sfreq=250)
    assert len(w) == 576 and w.table["recording"].nunique() == 12  # 2 sessions x 6 runs x 48 trials
    tree = call_offline(lambda: braindecode_audit.BNCI2014_001().get_data([1]), "BNCI2014_001 subject 1")[1]
    raw = tree["1test"]["3"]
    events = mne.find_events(raw, shortest_event=0, verbose=False)
    of_run = np.flatnonzero((w.table["session"] == "1test") & (w.table["run"] == "3"))
    assert np.array_equal(w.table["start"].iloc[of_run], events[:, 0] + 500)  # trial start + 2 s
    x, y, _ = dataset[int(of_run[5])]
    start = events[5, 0] + 500
    assert np.allclose(x, raw.get_data(picks="eeg", start=start, stop=start + 1000) * 1e6, rtol=1e-5, atol=1e-4)
    names = {code: name for name, code in braindecode_audit.BNCI2014_001().event_id.items()}
    assert y == braindecode_audit.CLASSES[names[events[5, 2]]]


def test_braindecode_example_makes_all_four_calls():
    split, predictions, difference, reliance = braindecode_audit.main()
    assert not split.errors and not predictions.errors
    [e1] = [f for f in predictions.findings if f.code == "E1"]
    assert e1.values["lo"] > 0.25 and len(e1.values["per_subject"]) == 6  # four classes: the network learned something
    assert {"F1", "F2", "F3"} <= codes(predictions) and codes(difference) == {"C1"}
    assert difference.findings[0].values["p"] is not None
    assert "W1" in codes(reliance) and "R1" in codes(reliance)


def test_openeegbench_example_audits_the_run_itself():
    """The audited predictions must be those Experiment.run() scored, not those of a second training."""
    audited = openeegbench_audit.audit(openeegbench_audit.experiment("ShallowFBCSPNet", epochs=3),
                                       claim="cross-subject", nuisances=[nc.Band(8, 30)])
    w, split = audited.windows, audited.split
    ours = balanced_accuracy_score(w.y[split["test"]], audited.y_pred)
    assert ours == pytest.approx(audited.results["test_balanced_accuracy"], abs=1e-12)
    assert set(w.table["subject"].iloc[split["train"]]) == {1, 2, 3}
    assert set(w.table["subject"].iloc[split["val"]]) == {4, 5, 6}
    assert set(w.table["subject"].iloc[split["test"]]) == {7, 8, 9}
    checked, predictions, reliance = audited.reports
    assert not checked.errors
    assert any("3 test subjects cannot support" in n for n in predictions.not_checked)  # too few people for an interval
    assert "W1" in codes(reliance)
    other = openeegbench_audit.audit(openeegbench_audit.experiment("EEGNet", epochs=3),
                                     claim="cross-subject", nuisances=[])
    assert np.array_equal(other.split["test"], split["test"])
    difference = nc.compare(w, audited.y_pred, other.y_pred, test=split["test"], claim="cross-subject")
    assert difference.findings[0].values["p"] is None  # three subjects cannot support one
