"""Stage 0 controls for check_reliance (docs/V3_ARCHITECTURE.md §4, NC-V3-001 M3). Kill rule: if these fail, reliance.py
is cut.

The taper and MAX_COLLATERAL were chosen on BNCI2014_001 subjects 1-3. Every control here uses subjects 4-9, one decoder
trained on their first sessions and tested on their second. The pass criteria (no detected drop and below 0.01; at least
80% of the whole-window drop) were fixed before these subjects were looked at.
"""

import numpy as np
import pytest
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy import signal
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline

import eeg_nullcheck as nc
from eeg_nullcheck import reliance
from eeg_nullcheck.pipelines import EpochBandpass


@pytest.fixture(scope="module")
def d(bnci_all):
    m = bnci_all.meta
    keep = (m["subject"] >= 4).to_numpy()
    m = m[keep]
    w = nc.Windows.from_columns(y=np.asarray(bnci_all.y)[keep], subject=m["subject"], session=m["session"],
                                run=m["run"], start=m["cue_sample"], stop=m["cue_sample"] + 500,
                                recording=m["subject"].astype(str) + "/" + m["session"] + "/" + m["run"])
    test = np.flatnonzero(w.table["session"] == w.table["session"].max())
    train = np.setdiff1d(np.arange(len(w)), test)
    return w, bnci_all.eeg[keep], bnci_all.aux["eog"][keep], train, test


def decoder(lo, hi, X, y):
    return make_pipeline(EpochBandpass(lo, hi), Covariances("oas"), TangentSpace(),
                         LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(X, y)


@pytest.fixture(scope="module")
def broad(d):
    w, X, _, train, _ = d
    return decoder(1, 40, X[train], w.y[train])


def reliance_of(model, d, nuisances, X=None):
    w, eeg, _, _, test = d
    return nc.check_reliance(getattr(model, "predict", model), eeg[test] if X is None else X, w, test=test, sfreq=250,
                             nuisances=nuisances)


def one(report, code):
    [f] = [f for f in report.findings if f.code == code]
    return f.values


def test_a_1_40_hz_decoder_does_not_rely_on_65_95_hz(d, broad):
    r = reliance_of(broad, d, [nc.Band(65, 95)])
    assert one(r, "W1")["lo"] > 0  # the decoder does use the trial, so "no drop" means something
    v = one(r, "R1")
    assert v["detected"] is False and abs(v["drop"]) < 0.01


def test_a_decoder_of_one_band_loses_its_signal_with_that_band(d):
    w, X, _, train, _ = d
    r = reliance_of(decoder(8, 30, X[train], w.y[train]), d, [nc.Band(8, 30), nc.Band(65, 95)])
    own, other = (f.values for f in r.findings if f.code == "R1")
    assert own["detected"] is True and own["share"] >= 0.8
    assert other["detected"] is False and abs(other["drop"]) < 0.01


def test_a_high_band_decoder_falls_with_the_high_band_or_is_not_checked(d):
    """The planned positive control. If this decoder has no usable signal on D-B, the tool must say so."""
    w, X, _, train, _ = d
    r = reliance_of(decoder(50, 95, X[train], w.y[train]), d, [nc.Band(45, 100)])
    if one(r, "W1")["lo"] > 0:
        assert one(r, "R1")["share"] >= 0.8
    else:
        assert not [f for f in r.findings if f.code == "R1"]
        assert any("no component can show a drop" in line for line in r.not_checked)


def test_channels_the_model_never_receives_have_a_drop_of_exactly_zero(d, broad):
    _, X, eog, _, test = d
    both = np.concatenate([X[test], eog[test]], axis=1)
    r = reliance_of(lambda x: broad.predict(x[:, :22]), d, [nc.Channels([22, 23, 24]), nc.Channels(range(22))], X=both)
    never, all_eeg = (f.values for f in r.findings if f.code == "R1")
    assert never["drop"] == never["lo"] == never["hi"] == 0.0
    assert all_eeg["drop"] == one(r, "W1")["drop"] and all_eeg["share"] == 1.0


def test_the_plain_fft_split_disturbs_the_window_edges_and_is_refused(d, broad, monkeypatch):
    """Window-edge control: the obvious implementation must fail where the shipped one passes."""
    w, X, _, _, test = d
    x, band = X[test], nc.Band(65, 95)
    freqs = np.fft.rfftfreq(500, 1 / 250)

    def plain(self, x, sfreq):
        return np.fft.irfft(np.fft.rfft(x) * ((freqs >= self.lo) & (freqs <= self.hi)), n=500)

    donor = reliance._donors(w.table["recording"].factorize()[0][test], 0)
    base = broad.predict(x)

    def changed(component):
        return np.mean(broad.predict(x - component + component[donor]) != base)

    clean, naive = changed(band.extract(x, 250)), changed(plain(band, x, 250))
    assert naive > 3 * clean
    monkeypatch.setattr(nc.Band, "extract", plain)
    r = reliance_of(broad, d, [band])
    assert not [f for f in r.findings if f.code == "R1"]
    assert any("disturbs other frequencies" in line for line in r.not_checked)


def test_low_passed_recordings_are_not_refused(d, broad):
    """Hosted datasets are often low-passed; an empty high band must not inflate the collateral measure."""
    _, X, _, _, test = d
    x = signal.sosfiltfilt(signal.butter(4, 40, output="sos", fs=250), X[test], axis=-1)
    r = reliance_of(broad, d, [nc.Band(8, 13)], X=x)
    assert one(r, "R1")["collateral"] <= reliance.MAX_COLLATERAL


def test_subject_level_labels_are_not_checked(ds004504_subset):
    ds = ds004504_subset
    w = nc.Windows.from_columns(y=ds.y, subject=ds.meta["subject"], recording=ds.meta["subject"])
    r = nc.check_reliance(lambda x: pytest.fail("predict was called"), ds.eeg, w, test=np.arange(len(w)), sfreq=250,
                          nuisances=[nc.Band(8, 13)])
    assert r.findings == () and any("single label" in line for line in r.not_checked)
