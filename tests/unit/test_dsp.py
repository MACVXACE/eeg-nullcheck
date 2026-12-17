"""DSP property tests (deterministic test signals only verify mathematical properties; CLAUDE.md §1)."""

import numpy as np
import pytest
from scipy import signal

from eeg_nullcheck import dsp
from eeg_nullcheck.config import locked
from eeg_nullcheck.errors import ContainerInvalid, SfreqNotResamplable

FS = 250.0


def tone(f, n, fs=FS, amp=1.0):
    t = np.arange(n) / fs
    return amp * np.sin(2 * np.pi * f * t)


@pytest.mark.parametrize("band", [(1.0, 40.0), (8.0, 30.0)])
def test_bandpass_padlen_and_gain(band):
    sos = dsp.bandpass_sos(*band)
    ntaps = 2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())
    assert 3 * ntaps < 325  # fits even P5's 325-sample window
    mid = np.sqrt(band[0] * band[1])
    x = np.vstack([tone(mid, 500), tone(band[1] + 20, 500)])
    y = dsp.bandpass_epochs(x[None], *band)[0]
    c = slice(125, 375)
    assert 0.95 <= np.std(y[0, c]) / np.std(x[0, c]) <= 1.05
    assert np.std(y[1, c]) / np.std(x[1, c]) <= 0.05


@pytest.mark.parametrize("sf_in,n_in", [(1000.0, 2000), (500.0, 1000), (250.0, 500), (1000.0, 1300)])
def test_resample_lengths(sf_in, n_in):
    up, down = dsp.resample_factors(sf_in)
    out = dsp.prepare_epoch(tone(10, n_in, sf_in)[None], sf_in, 50.0)
    assert out.shape == (1, -(-n_in * up // down))


def test_resample_factor_limit():
    assert dsp.resample_factors(512.0) == (125, 256)  # NC-16: BioSemi 512 Hz must be accepted
    with pytest.raises(SfreqNotResamplable):
        dsp.resample_factors(250.0 * 1.0007)


def test_demean_before_resample_removes_dc_transient():
    """NC-10: a large DC offset must not inject an edge transient."""
    base = tone(10, 2000, 1000.0, amp=20e-6)
    with_dc = base + 5e-3  # 5 mV amplifier offset, 250x the signal amplitude
    a = dsp.prepare_epoch(base[None], 1000.0, 60.0)
    b = dsp.prepare_epoch(with_dc[None], 1000.0, 60.0)
    assert np.max(np.abs(a - b)) < 1e-12


def test_notch_attenuates_line_and_passes_alpha():
    for line in (50.0, 60.0):
        y = dsp.prepare_epoch(np.vstack([tone(line, 500), tone(10, 500)]), FS, line)
        c = slice(125, 375)
        assert np.std(y[0, c]) / np.std(tone(line, 500)[c]) < 0.1
        assert 0.98 <= np.std(y[1, c]) / np.std(tone(10, 500)[c]) <= 1.02


def test_second_harmonic_rule():
    assert len(dsp.notch_sos(50.0)) == 2   # 100 Hz < 112.5
    assert len(dsp.notch_sos(60.0)) == 1   # 120 Hz >= 112.5


def test_psd_cover_equals_scipy_welch_at_500():
    rng = np.random.default_rng(0)  # deterministic property input (tests/unit only)
    x = rng.standard_normal((3, 500))
    f, p = dsp.psd_cover(x)
    f2, p2 = signal.welch(x, fs=FS, nperseg=250, noverlap=125, detrend="constant", axis=-1)
    np.testing.assert_allclose(f, f2)
    np.testing.assert_allclose(p, p2, rtol=1e-12, atol=0)


@pytest.mark.parametrize("n", [250, 325, 500, 501, 1000])
def test_cover_offsets_tile_everything(n):
    offs = dsp.cover_offsets(n, 250)
    assert offs[0] == 0 and offs[-1] + 250 == n
    if len(offs) > 1:
        assert np.max(np.diff(offs)) <= 125  # >= 50% overlap, no gaps


def test_p5_window_offsets_documented():
    assert dsp.cover_offsets(325, 250).tolist() == [0, 75]
    with pytest.raises(ContainerInvalid):
        dsp.cover_offsets(249, 250)


def test_line_exclusions():
    assert dsp.line_exclusions(50.0) == [(50.0, 2.0), (100.0, 2.0)]
    assert dsp.line_exclusions(60.0) == [(60.0, 2.0)]


def test_locked_guard_consistency():
    cfg = locked()["signal"]
    assert cfg["pre_window_s"][1] <= -cfg["guard_s"]
