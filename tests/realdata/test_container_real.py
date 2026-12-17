"""Container contents on real data, incl. sanity gate S6 (EOG on BNCI, EMG on Lee)."""

import dataclasses

import numpy as np
import pytest

from eeg_nullcheck.errors import ContainerInvalid


def test_bnci_s1(bnci_s1):
    ds = bnci_s1
    assert ds.eeg.shape[1:] == (22, 500)
    assert list(ds.aux) == ["eog"] and ds.aux_ch_names["eog"] == ["EOG1", "EOG2", "EOG3"]
    assert ds.line_freq == 50.0 and ds.label_scope == "trial"
    assert ds.classes == ["left_hand", "right_hand"]
    assert sorted(ds.meta["session"].unique()) == ["0train", "1test"]
    assert ds.meta.groupby("session")["run"].nunique().tolist() == [6, 6]
    assert len(ds.y) == 288  # 12 runs x 24 left/right trials (48 trials/run, 4 classes x 12)


def test_lee_s1(lee_s1):
    ds = lee_s1
    assert ds.eeg.shape[1:] == (62, 500)
    assert list(ds.aux) == ["emg"] and ds.aux_ch_names["emg"] == ["EMG1", "EMG2", "EMG3", "EMG4"]
    assert ds.line_freq == 60.0 and ds.label_scope == "trial"
    assert sorted(ds.meta["session"].unique()) == ["1", "2"]
    assert len(ds.y) == 400


def test_ds004504_subset(ds004504_subset):
    ds = ds004504_subset
    assert ds.eeg.shape[1:] == (19, 500)
    assert ds.aux == {} and ds.eeg_pre is None
    assert ds.line_freq == 50.0 and ds.label_scope == "subject"
    assert set(ds.classes) == {"A", "C"}


def test_container_rejects_wrong_sfreq_and_nonfinite(bnci_s1):
    with pytest.raises(ContainerInvalid):
        dataclasses.replace(bnci_s1, sfreq=500.0)
    bad = bnci_s1.eeg.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ContainerInvalid):
        dataclasses.replace(bnci_s1, eeg=bad)
