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


def make_lr(seed: int) -> LogisticRegression:
    """The locked logistic regression (SPEC §3.5)."""
    lr = locked()["estimators"]["lr"]
    return LogisticRegression(solver=str(lr["solver"]), C=float(lr["C"]), max_iter=int(lr["max_iter"]),
                              random_state=seed)


def make_ts_lr(seed: int) -> Pipeline:
    lo, hi = (float(v) for v in locked()["estimators"]["bandpass_hz"])
    return make_pipeline(EpochBandpass(lo, hi), Covariances(estimator="oas"),
                         TangentSpace(metric="riemann"), StandardScaler(), make_lr(seed))


def make_psd_lr(seed: int) -> Pipeline:
    cfg = locked()["estimators"]
    lo, hi = (float(v) for v in cfg["bandpass_hz"])
    plo, phi = (float(v) for v in cfg["psd_band_hz"])
    return make_pipeline(EpochBandpass(lo, hi), LogPSD(plo, phi), StandardScaler(), make_lr(seed))


DEFAULTS = {"ts-lr": make_ts_lr, "psd-lr": make_psd_lr}

# Caching contract (SPEC §4.2, NC-11, NC-25). Matched by EXACT type (not isinstance), so a user
# subclass that overrides fit/transform is never treated as cacheable.
#   STATELESS: fit() is a no-op and transform() acts on each epoch independently. Outputs may be
#              computed once for every epoch, before any split, without leaking across epochs.
#   UNSUPERVISED_FITTED: fit() ignores y. Fitted once per fold on that fold's training epochs only;
#              its train/test outputs are reused across permutations of y.
STATELESS_TYPES: tuple[type, ...] = (EpochBandpass, LogPSD, Covariances)
UNSUPERVISED_FITTED_TYPES: tuple[type, ...] = (TangentSpace, StandardScaler)


def cache_plan(estimator: Any) -> tuple[list[Any], list[Any], list[Any]]:
    """Split an estimator into (stateless prefix, per-fold unsupervised steps, supervised tail).

    Non-Pipeline estimators -> ([], [], [estimator]): everything is refit for every fold and permutation.
    The tail always keeps at least the final step.
    """
    if not isinstance(estimator, Pipeline):
        return [], [], [estimator]
    steps = [step for _, step in estimator.steps]
    i = 0
    while i < len(steps) - 1 and type(steps[i]) in STATELESS_TYPES:
        i += 1
    j = i
    while j < len(steps) - 1 and type(steps[j]) in UNSUPERVISED_FITTED_TYPES:
        j += 1
    return steps[:i], steps[i:j], steps[j:]
