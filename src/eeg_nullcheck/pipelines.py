"""Default estimators 'ts-lr' and 'psd-lr' (SPEC §3.5). LOCKED at Gate 2.

Every step before the classifier is unsupervised (ignores y), which is what makes per-fold feature
caching valid for permutation nulls of the built-in pipelines (SPEC §4.2, NC-11).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from eeg_nullcheck.config import locked
from eeg_nullcheck.dsp import band_mask, bandpass_epochs, psd_cover

UNSUPERVISED_PREFIX_SAFE = ("ts-lr", "psd-lr")


class EpochBandpass(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Epoch-local zero-phase Butterworth band-pass (N=4, SOS)."""

    def __init__(self, lo: float = 1.0, hi: float = 40.0) -> None:
        self.lo = lo
        self.hi = hi

    def fit(self, X: NDArray[np.float64], y: Any = None) -> EpochBandpass:
        return self

    def transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return bandpass_epochs(np.asarray(X, dtype=np.float64), self.lo, self.hi)


class LogPSD(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """log10 fully covering Welch PSD per channel, bins in [lo, hi], flattened (channels x bins)."""

    def __init__(self, lo: float = 1.0, hi: float = 40.0,
                 exclude: tuple[tuple[float, float], ...] = ()) -> None:
        self.lo = lo
        self.hi = hi
        self.exclude = exclude

    def fit(self, X: NDArray[np.float64], y: Any = None) -> LogPSD:
        return self

    def transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        freqs, psd = psd_cover(np.asarray(X, dtype=np.float64))
        sel = psd[..., band_mask(freqs, self.lo, self.hi, list(self.exclude))]
        if np.any(sel <= 0):
            raise ValueError("non-positive PSD value; refusing to clip (SPEC §3.5)")
        return np.log10(sel).reshape(len(X), -1)


def _lr(seed: int) -> LogisticRegression:
    lr = locked()["estimators"]["lr"]
    return LogisticRegression(solver=str(lr["solver"]), C=float(lr["C"]), max_iter=int(lr["max_iter"]),
                              random_state=seed)


def make_ts_lr(seed: int) -> Pipeline:
    lo, hi = (float(v) for v in locked()["estimators"]["bandpass_hz"])
    return make_pipeline(EpochBandpass(lo, hi), Covariances(estimator="oas"),
                         TangentSpace(metric="riemann"), StandardScaler(), _lr(seed))


def make_psd_lr(seed: int) -> Pipeline:
    cfg = locked()["estimators"]
    lo, hi = (float(v) for v in cfg["bandpass_hz"])
    plo, phi = (float(v) for v in cfg["psd_band_hz"])
    return make_pipeline(EpochBandpass(lo, hi), LogPSD(plo, phi), StandardScaler(), _lr(seed))


DEFAULTS = {"ts-lr": make_ts_lr, "psd-lr": make_psd_lr}
