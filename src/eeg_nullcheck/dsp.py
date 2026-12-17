"""Epoch-local signal processing (SPEC §2.3, §3.5).

Every function here acts on the samples of one epoch window (last axis = time). NullCheck never
filters, notches or resamples continuous recordings, so no sample outside an epoch window can
influence that epoch. That is the primary leakage guarantee for P5 (SPEC §3.3).
"""

from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
from numpy.typing import NDArray
from scipy import signal

from eeg_nullcheck.config import locked
from eeg_nullcheck.errors import ContainerInvalid, SfreqNotResamplable

FloatArray = NDArray[np.float64]


def resample_factors(sfreq_in: float, sfreq_out: float | None = None) -> tuple[int, int]:
    """Return (up, down) of the reduced fraction sfreq_out / sfreq_in.

    Raises NC-E008 if the rate is not an exact decimal or max(up, down) exceeds the locked limit.
    """
    cfg = locked()["signal"]
    out = float(cfg["sfreq"]) if sfreq_out is None else sfreq_out
    frac = Fraction(Decimal(repr(float(out)))) / Fraction(Decimal(repr(float(sfreq_in))))
    up, down = frac.numerator, frac.denominator
    limit = int(cfg["max_resample_factor"])
    if max(up, down) > limit:
        raise SfreqNotResamplable(
            f"source sfreq {sfreq_in} Hz -> {out} Hz needs up/down = {up}/{down} (limit {limit})"
        )
    return up, down


def notch_sos(line_freq: float, fs: float | None = None) -> list[NDArray[np.float64]]:
    """SOS notch filters at line_freq and 2*line_freq (if below the locked ceiling)."""
    cfg = locked()["signal"]
    fs_ = float(cfg["sfreq"]) if fs is None else fs
    freqs = [line_freq]
    if 2 * line_freq < float(cfg["notch_second_harmonic_below_hz"]):
        freqs.append(2 * line_freq)
    out: list[NDArray[np.float64]] = []
    for f0 in freqs:
        b, a = signal.iirnotch(f0, float(cfg["notch_q"]), fs=fs_)
        out.append(np.asarray(signal.tf2sos(b, a), dtype=np.float64))
    return out


def prepare_epoch(x: FloatArray, sfreq_in: float, line_freq: float) -> FloatArray:
    """Container processing for one epoch, locked order (SPEC §2.3, NC-10).

    1. subtract each channel's mean (removes amplifier DC before resampling);
    2. resample_poly to 250 Hz with padtype="line" (no zero-padding step transient);
    3. notch at line_freq (and 2*line_freq if < 112.5 Hz), sosfiltfilt, epoch-local.

    x: (n_channels, n_times) volts at sfreq_in. Returns float64 (n_channels, n_times_250).
    """
    if x.ndim != 2:
        raise ContainerInvalid(f"prepare_epoch expects (n_channels, n_times), got {x.shape}")
    cfg = locked()["signal"]
    y = np.asarray(x, dtype=np.float64)
    y = y - y.mean(axis=-1, keepdims=True)
    up, down = resample_factors(sfreq_in)
    if (up, down) != (1, 1):
        y = signal.resample_poly(y, up, down, axis=-1, padtype=str(cfg["resample_padtype"]))
    for sos in notch_sos(line_freq):
        y = signal.sosfiltfilt(sos, y, axis=-1)
    return np.ascontiguousarray(y, dtype=np.float64)


def bandpass_sos(lo: float, hi: float, fs: float | None = None) -> NDArray[np.float64]:
    """Locked epoch band-pass design: Butterworth N=4, SOS (SPEC §3.5)."""
    cfg = locked()
    fs_ = float(cfg["signal"]["sfreq"]) if fs is None else fs
    order = int(cfg["estimators"]["butter_order"])
    return np.asarray(signal.butter(order, [lo, hi], btype="bandpass", output="sos", fs=fs_),
                      dtype=np.float64)


def bandpass_epochs(x: FloatArray, lo: float, hi: float, fs: float | None = None) -> FloatArray:
    """Zero-phase band-pass of epochs along the last axis (epoch-local)."""
    return np.asarray(signal.sosfiltfilt(bandpass_sos(lo, hi, fs), x, axis=-1), dtype=np.float64)


def cover_offsets(n_times: int, nperseg: int) -> NDArray[np.int64]:
    """Segment start offsets that tile [0, n_times) completely with >= 50% overlap (NC-14).

    k = ceil((n - nperseg) / (nperseg // 2)) + 1 segments, starts at round(linspace(0, n - nperseg, k)).
    For n = 500, nperseg = 250 this is [0, 125, 250] (identical to scipy.signal.welch with
    noverlap=125). For P5's n = 325 it is [0, 75]: no trailing sample is dropped.
    """
    if n_times < nperseg:
        raise ContainerInvalid(f"PSD needs at least nperseg={nperseg} samples, got {n_times}")
    if n_times == nperseg:
        return np.zeros(1, dtype=np.int64)
    k = math.ceil((n_times - nperseg) / (nperseg // 2)) + 1
    return np.round(np.linspace(0, n_times - nperseg, k)).astype(np.int64)


def psd_cover(x: FloatArray, fs: float | None = None,
              nperseg: int | None = None) -> tuple[FloatArray, FloatArray]:
    """Welch PSD (Hann, constant detrend, density, one-sided) over fully covering segments.

    x: (..., n_times). Returns (freqs, psd) with psd shape (..., nperseg // 2 + 1).
    """
    cfg = locked()
    fs_ = float(cfg["signal"]["sfreq"]) if fs is None else fs
    nps = int(cfg["estimators"]["psd_nperseg"]) if nperseg is None else nperseg
    offsets = cover_offsets(x.shape[-1], nps)
    win = signal.get_window("hann", nps)
    scale = 1.0 / (fs_ * float(np.sum(win**2)))
    acc = np.zeros((*x.shape[:-1], nps // 2 + 1), dtype=np.float64)
    for o in offsets:
        seg = x[..., o:o + nps]
        seg = seg - seg.mean(axis=-1, keepdims=True)
        spec = np.abs(np.fft.rfft(seg * win, axis=-1)) ** 2 * scale
        if nps % 2 == 0:
            spec[..., 1:-1] *= 2.0
        else:
            spec[..., 1:] *= 2.0
        acc += spec
    freqs = np.fft.rfftfreq(nps, d=1.0 / fs_)
    return freqs, acc / len(offsets)


def band_mask(freqs: FloatArray, lo: float, hi: float,
              exclude: list[tuple[float, float]] | None = None) -> NDArray[np.bool_]:
    """Boolean mask for lo <= f <= hi, removing |f - center| <= halfwidth for each exclusion."""
    mask = (freqs >= lo) & (freqs <= hi)
    for center, hw in exclude or []:
        mask &= np.abs(freqs - center) > hw
    return mask


def line_exclusions(line_freq: float) -> list[tuple[float, float]]:
    """Line-noise bands excluded from P6 features: line ± hw and 2·line ± hw (if below ceiling)."""
    cfg = locked()
    hw = float(cfg["p6"]["line_exclusion_halfwidth_hz"])
    ceiling = float(cfg["signal"]["notch_second_harmonic_below_hz"])
    out = [(line_freq, hw)]
    if 2 * line_freq < ceiling:
        out.append((2 * line_freq, hw))
    return out
