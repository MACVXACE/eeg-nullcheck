"""from_epochs / from_arrays on real BNCI2014_001 subject 1 (SPEC §2.1, NC-38).

The mne.Epochs are cut from the same MOABB raws the verified builder reads (cue-anchored, no baseline, no
filtering), so both API builders must reproduce build_moabb's container bit for bit. Error paths use the real
arrays with a field removed or altered.
"""

import mne
import numpy as np
import pandas as pd
import pytest
from moabb.datasets import BNCI2014_001

import eeg_nullcheck as nc
import eeg_nullcheck.probes.audit as au
from eeg_nullcheck.builders._common import call_offline
from eeg_nullcheck.builders.moabb import _events
from eeg_nullcheck.errors import ContainerInvalid, LineFreqUnknown, SfreqNotResamplable, TooFewSubjectsPerClass

CLASSES = ("left_hand", "right_hand")


@pytest.fixture(scope="module")
def epochs(bnci_s1):  # bnci_s1 first: its manifest check covers the files read here
    ds = BNCI2014_001()
    tree = call_offline(lambda: ds.get_data([1]), "BNCI2014_001 subject 1")[1]
    event_id = {c: int(ds.event_id[c]) for c in CLASSES}
    parts = []
    for sess in sorted(tree):
        for run in sorted(tree[sess]):
            raw = tree[sess][run]
            ev = _events(raw, list(event_id.values())).copy()
            ev[:, 0] += round(float(ds.interval[0]) * raw.info["sfreq"])  # time 0 = cue
            md = pd.DataFrame({"subject": [1] * len(ev), "session": str(sess), "run": str(run)})
            parts.append(mne.Epochs(raw, ev, event_id=event_id, tmin=-1.5, tmax=2.5, baseline=None, preload=True,
                                    metadata=md, verbose=False))
    ep = mne.concatenate_epochs(parts, verbose=False)
    assert len(ep) == bnci_s1.n_epochs
    return ep


@pytest.fixture(scope="module")
def arrays(epochs, bnci_s1):
    eeg = epochs.get_data(picks="eeg")
    eog = epochs.get_data(picks="eog")
    m = bnci_s1.meta
    return {"X": eeg[:, :, 500:1000], "y": np.asarray(bnci_s1.y), "sfreq": 250.0, "ch_names": bnci_s1.ch_names,
            "subject": m["subject"].to_numpy(), "session": m["session"].to_numpy(), "run": m["run"].to_numpy(),
            "trial_index": m["trial_index_in_run"].to_numpy(), "aux": {"eog": eog[:, :, 500:1000]},
            "X_pre": eeg[:, :, 0:325], "line_freq": 50.0}


def assert_same_container(got, ref):
    assert np.array_equal(got.eeg, ref.eeg)
    assert got.aux.keys() == ref.aux.keys() and all(np.array_equal(got.aux[k], ref.aux[k]) for k in ref.aux)
    assert got.aux_ch_names == ref.aux_ch_names and got.ch_names == ref.ch_names
    assert np.array_equal(np.asarray(got.y).astype(str), np.asarray(ref.y).astype(str))
    assert np.array_equal(got.pre_valid, ref.pre_valid)
    assert np.array_equal(got.eeg_pre, ref.eeg_pre, equal_nan=True)
    for col in ("subject", "session", "run", "trial_index_in_run"):
        assert np.array_equal(got.meta[col].astype(str).to_numpy(), ref.meta[col].astype(str).to_numpy()), col
    assert (got.line_freq, got.label_scope, got.classes) == (ref.line_freq, ref.label_scope, ref.classes)


def test_from_epochs_reproduces_moabb_builder(epochs, bnci_s1):
    ds = nc.from_epochs(epochs, subject="subject", session="session", run="run", task_window=(0.5, 2.5),
                        line_freq=50.0)
    assert_same_container(ds, bnci_s1)
    assert ds.provenance["builder"] == "epochs" and "filtering history unverified" in ds.provenance["processing"]
    assert ds.provenance["baseline"] is None


def test_from_arrays_reproduces_moabb_builder(arrays, bnci_s1):
    assert_same_container(nc.from_arrays(**arrays), bnci_s1)


def test_audit_on_api_container_matches_builder(arrays, bnci_s1):
    """P1 and P4 (no estimator fits) give identical results on the API container and the verified builder."""
    def probes(ds):
        r = au.audit(ds, probes=["P1", "P4"]).to_dict()["probes"]
        return {k: {kk: vv for kk, vv in v.items() if kk != "runtime_s"} for k, v in r.items()}
    assert probes(nc.from_arrays(**arrays)) == probes(bnci_s1)


def test_unknown_trial_order_and_missing_pre_window(epochs, bnci_s1):
    ds = nc.from_epochs(epochs, subject="subject", task_window=(0.5, 2.5), line_freq=50.0)  # no run column
    assert (ds.meta["trial_index_in_run"] == -1).all() and ds.provenance["trial_order"].startswith("unknown")
    r = au.audit(ds, probes=["P4"]).to_dict()["probes"]["P4"]["verdict"]
    assert r == {"state": "SKIPPED", "reason": "trial order unknown"}
    late = nc.from_epochs(epochs.copy().crop(tmin=0.0), subject="subject", session="session", run="run",
                          task_window=(0.5, 2.5), line_freq=50.0)
    assert late.eeg_pre is None and late.provenance["pre_window"].startswith("not available")
    assert np.array_equal(late.eeg, bnci_s1.eeg)


def test_invalid_pre_window_rows_stay_nan(arrays, bnci_s1):
    pre = arrays["X_pre"].copy()
    pre[[3, 17]] = np.nan  # those two epochs' pre-windows unavailable
    ds = nc.from_arrays(**{**arrays, "X_pre": pre})
    assert ds.pre_valid.sum() == bnci_s1.n_epochs - 2 and not ds.pre_valid[[3, 17]].any()
    assert np.isnan(ds.eeg_pre[[3, 17]]).all()
    keep = np.setdiff1d(np.arange(bnci_s1.n_epochs), [3, 17])
    assert np.array_equal(ds.eeg_pre[keep], bnci_s1.eeg_pre[keep])


@pytest.mark.parametrize(("change", "error"), [
    ({"line_freq": None}, LineFreqUnknown),
    ({"line_freq": 55.0}, LineFreqUnknown),
    ({"sfreq": 333.33}, SfreqNotResamplable),
    ({"label_scope": "subject"}, ContainerInvalid),  # labels vary within the subject
    ({"label_scope": "session"}, ContainerInvalid),
    ({"aux_key": "ecg"}, ContainerInvalid),
    ({"drop_label": True}, ContainerInvalid),
    ({"drop_channel_name": True}, ContainerInvalid),
    ({"nan_epoch": True}, ContainerInvalid),
    ({"partial_nan_pre": True}, ContainerInvalid),
    ({"short_pre": True}, ContainerInvalid),
    ({"repeat_trial_index": True}, ContainerInvalid),
    ({"one_class": True}, ContainerInvalid),
    ({"subject_level_two_subjects": True}, TooFewSubjectsPerClass),
])
def test_from_arrays_rejects_altered_real_inputs(arrays, change, error):
    a = dict(arrays)
    for k, v in change.items():
        if k in ("line_freq", "sfreq", "label_scope"):
            a[k] = v
        elif k == "aux_key":
            a["aux"] = {v: a["aux"]["eog"]}
        elif k == "drop_label":
            a["y"] = a["y"][:-1]
        elif k == "drop_channel_name":
            a["ch_names"] = a["ch_names"][:-1]
        elif k == "nan_epoch":
            a["X"] = a["X"].copy()
            a["X"][5, 0, 10] = np.nan
        elif k == "partial_nan_pre":
            a["X_pre"] = a["X_pre"].copy()
            a["X_pre"][5, 0, :10] = np.nan
        elif k == "short_pre":
            a["X_pre"] = a["X_pre"][:, :, :324]
        elif k == "repeat_trial_index":
            a["trial_index"] = np.zeros_like(a["trial_index"])
        elif k == "one_class":
            a["y"] = np.full(len(a["y"]), a["y"][0])
        elif k == "subject_level_two_subjects":  # sessions relabelled as subjects, label = session
            a["subject"] = a["session"]
            a["y"] = a["session"]
    with pytest.raises(error):
        nc.from_arrays(**a)


def test_from_epochs_rejects_altered_real_inputs(epochs):
    kw = {"subject": "subject", "session": "session", "run": "run", "task_window": (0.5, 2.5), "line_freq": 50.0}
    with pytest.raises(ContainerInvalid, match="not a column"):
        nc.from_epochs(epochs, **{**kw, "subject": "participant"})
    with pytest.raises(ContainerInvalid, match="locked P5 window"):
        nc.from_epochs(epochs, **kw, pre_window=(-1.0, -0.2))
    with pytest.raises(ContainerInvalid, match="not inside the epochs"):
        nc.from_epochs(epochs, **{**kw, "task_window": (2.0, 3.0)})
    with pytest.raises(ContainerInvalid, match=r"needs mne\.Epochs"):
        nc.from_epochs(epochs.get_data(), **kw)
    no_lf = epochs.copy()
    with no_lf.info._unlock():
        no_lf.info["line_freq"] = None
    with pytest.raises(LineFreqUnknown):
        nc.from_epochs(no_lf, **{**kw, "line_freq": None})
    with pytest.raises(LineFreqUnknown, match="disagrees"):
        lf50 = epochs.copy()
        with lf50.info._unlock():
            lf50.info["line_freq"] = 50.0
        nc.from_epochs(lf50, **{**kw, "line_freq": 60.0})
