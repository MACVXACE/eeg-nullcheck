"""check_reliance: which part of the signal does a trained model lose accuracy without? (docs/V3_ARCHITECTURE.md §3.3)

Every test window gets one component (a frequency band or a channel group) of another real window of the same recording.
Nothing is generated, zeroed, saved or used for fitting (CLAUDE.md §1). The rest of the window stays as recorded, so an
accuracy drop means the model needed that component to match the trial.

How to read a drop (evidence: results/v3/stage0/, docs/LIMITATIONS.md):
- The raw drop and its interval are always reported. Only the word "reliance" needs a band drop of at least
  MIN_BAND_DROP = 0.01, a floor locked at the end of the M3 Stage 0 controls, before any M4 or M5 result.
- Band drops read slightly low: the taper leaves some of each trial's own band at the window edges.
- For high bands (50-95 Hz) the positive control rests on one dataset, Lee2019_MI, and a decoder with a balanced
  accuracy of only 0.528. On BNCI2014_001 that decoder had no usable signal.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal.windows import tukey

from eeg_nullcheck.core.stats import make_rng, permute_labels_within_run
from eeg_nullcheck.errors import WindowsInvalid
from eeg_nullcheck.evaluate import ARGMAX, _counts, _interval, _labels, _range, _subjects, _too_few
from eeg_nullcheck.findings import Finding, Report
from eeg_nullcheck.probes.scoring import CountTable, score
from eeg_nullcheck.split import _indices
from eeg_nullcheck.windows import Windows

Array = np.ndarray[Any, Any]
SWAPS = 20
TAPER = 0.2            # share of the window that fades the swapped band in and out
MAX_COLLATERAL = 0.12  # both fixed on BNCI2014_001 subjects 1-3; controls in tests/realdata/test_reliance_real.py
MIN_BAND_DROP = 0.01   # the tolerance of the unrelated-band controls: smaller drops can be leakage
GUARD_HZ = 2.0         # next to the band the taper blurs its edge; not counted as collateral
SLICE_HZ = 4.0
PIECE = 2**20          # samples whose spectra are held at once: about 40 MB per array, whatever the window size
MAX_UNSTABLE = 0.01    # rounding may flip a borderline window; dropout or batch statistics flip more


@dataclass(frozen=True)
class Band:
    """A frequency band in Hz."""

    lo: float
    hi: float

    def __str__(self) -> str:
        return f"{self.lo:g}-{self.hi:g} Hz"

    def extract(self, x: Array, sfreq: float) -> Array:
        """The band of each window. The line through its end points is removed first and the result is tapered:
        otherwise the FFT sees a jump at the window edge, and swapping the band disturbs every other frequency."""
        n = x.shape[-1]
        freqs = np.fft.rfftfreq(n, 1 / sfreq)
        line = x[..., :1] + (x[..., -1:] - x[..., :1]) * np.linspace(0, 1, n)
        spectrum = np.fft.rfft(x - line) * ((freqs >= self.lo) & (freqs <= self.hi))
        return np.asarray(np.fft.irfft(spectrum, n=n) * tukey(n, TAPER))


@dataclass(frozen=True)
class Channels:
    """A channel group, by name (needs `ch_names`) or by position in the model input."""

    channels: Sequence[str | int]

    def __str__(self) -> str:
        return "channels " + ", ".join(str(c) for c in self.channels)


def check_reliance(predict: Callable[[Array], Any], X_test: Any, windows: Windows, *, test: Any, sfreq: float,
                   nuisances: Sequence[Band | Channels], ch_names: Sequence[str] | None = None,
                   batch_size: int = 256) -> Report:
    """Swap each nuisance between windows of one recording and report how much accuracy the model loses.

    `predict` maps an array (windows, channels, times) to one class label per window; put a network in evaluation mode
    first. It gets a new, writable, contiguous array with the dtype of `X_test`. `X_test` holds the test windows in the
    order of `test` and may be memory-mapped: `batch_size` windows are read at a time. For cross-validation, call once
    per fold. The whole-window swap is always reported: it sets the scale for the components.
    """
    order = _indices({"train": [0], "test": test}, len(windows))["test"]
    parts = _validate(X_test, len(order), sfreq, nuisances, ch_names)
    recording = windows.table["recording"].factorize()[0][order]
    labels = windows.table.iloc[order].groupby(recording)["y"].nunique()
    rows = np.flatnonzero(np.isin(recording, labels.index[labels > 1]))
    if len(rows) == 0:
        return Report(None, (), (f"reliance: NOT evaluated on any of the {len(order)} test windows, because every "
                                 "recording has a single label: swapping within it cannot separate a component from "
                                 "its label",))
    not_checked, scope = [], ""
    if len(rows) < len(order):
        scope = f" on {len(rows)} of {len(order)} test windows ({len(rows) / len(order):.0%})"
        not_checked.append(f"reliance on {len(order) - len(rows)} of {len(order)} test windows: their recordings have "
                           "a single label")

    def run(swap: Callable[[Array, Array], Array] | None, idx: Array, donor: Array, size: int) -> Array:
        out = []
        for i in range(0, len(idx), size):
            x = _load(X_test, idx[i:i + size])
            if swap is not None:
                x = swap(x, _load(X_test, donor[i:i + size]))
            out.append(_batch_labels(predict(np.ascontiguousarray(x)), len(x)))
        return np.concatenate(out)

    base = run(None, rows, rows, batch_size)
    again = run(None, rows[::-1], rows[::-1], max(1, min(batch_size, len(rows)) // 2))[::-1]
    if np.mean(base != again) > MAX_UNSTABLE:
        raise WindowsInvalid(f"predict gave other labels for {np.mean(base != again):.0%} of the windows when batched "
                             "differently. Put the network in evaluation mode, e.g. model.eval()")

    def table(predictions: list[Array]) -> CountTable:
        counts = [_counts(windows, _labels(windows, p, [{"test": rows}], "predict"), order[rows]) for p in predictions]
        return CountTable(counts[0].subjects, counts[0].classes, np.mean([c.correct for c in counts], axis=0),
                          counts[0].total)

    donors = [_donors(recording[rows], k) for k in range(SWAPS)]
    model, whole = table([base]), table([base[d] for d in donors])
    n = len(model.subjects)
    baseline = score(model, "pooled")
    drop, lo, hi = _drop(model, whole)
    used = {"windows": len(rows), "test_windows": len(order)}
    findings = [Finding("W1", "info", f"whole-window swap: balanced accuracy falls from {baseline:.3f} by {drop:+.3f}"
                        f"{_range(lo, hi, '+')}{scope or f' on {len(rows)} windows'} from {_subjects(n)}. This is the "
                        "scale for the components",
                        values={"score": baseline, "drop": drop, "lo": lo, "hi": hi, **used})]
    if drop <= 0 or (lo is not None and lo <= 0):
        not_checked.append("reliance on " + ", ".join(str(p) for p in nuisances) + ": the model does no better "
                           "with a window's own signal than with another window of the recording, so no component can "
                           "show a drop")
        return Report(None, tuple(findings), (*not_checked, *_too_few(n)))

    for part, columns in parts:
        collateral = None
        if isinstance(part, Band):
            collateral = _collateral(X_test, rows, rows[donors[0]], part, sfreq, batch_size)
            if collateral > MAX_COLLATERAL:
                not_checked.append(f"reliance on {part}: NOT evaluated. With windows of "
                                   f"{np.shape(X_test)[-1] / sfreq:g} s, swapping it disturbs other frequencies by up "
                                   f"to {collateral:.0%} (limit {MAX_COLLATERAL:.0%}). Use windows of about 2 s or "
                                   "longer")
                continue
        swap = _swapper(part, columns, sfreq)
        cost = _drop(model, table([run(swap, rows, rows[d], batch_size) for d in donors]))
        found = _finding(part, cost, drop, collateral, scope)
        found.values.update(used)
        findings.append(found)
    return Report(None, tuple(findings), (*not_checked, *_too_few(n)))


def _finding(part: Band | Channels, cost: tuple[float, float | None, float | None], whole: float,
             collateral: float | None, scope: str = "") -> Finding:
    drop, lo, hi = cost
    share, detected = drop / whole, None if lo is None else lo > 0
    unresolved = bool(detected) and isinstance(part, Band) and drop < MIN_BAND_DROP
    detected = False if unresolved else detected
    text = f"{part} swapped: balanced accuracy falls by {drop:+.3f}{_range(lo, hi, '+')}{scope}"
    if detected is None:
        text += f", {share:.0%} of the whole-window drop"
    elif unresolved:
        text += f": below the {MIN_BAND_DROP:g} a band swap can resolve, so not evidence of reliance"
    elif detected:
        text += f": the model loses accuracy without it, {share:.0%} of the whole-window drop"
    else:
        text += (": no drop detected. This does not show that the model ignores it, because other components may carry "
                 "the same information")
    return Finding("R1", "info", text, values={"component": str(part), "drop": drop, "lo": lo, "hi": hi, "share": share,
                                               "detected": detected, "collateral": collateral})


def _drop(model: CountTable, swapped: CountTable) -> tuple[float, float | None, float | None]:
    def stat(r: Array | None = None) -> float:
        return score(model, "pooled", r) - score(swapped, "pooled", r)

    return stat(), *_interval(stat, len(model.subjects))


def _donors(recording: Array, k: int) -> Array:
    """For every row, a row of the same recording. Uses the locked permutation only (tests/synthetic_allowlist.txt)."""
    return permute_labels_within_run(np.arange(len(recording)), recording, make_rng(0, "v3", "donors", k))


def _swapper(part: Band | Channels, columns: list[int], sfreq: float) -> Callable[[Array, Array], Array]:
    def swap(x: Array, donor: Array) -> Array:
        if isinstance(part, Band):
            return np.asarray(x + (part.extract(donor, sfreq) - part.extract(x, sfreq)), dtype=x.dtype)
        out = x.copy()
        out[:, columns] = donor[:, columns]
        return out

    return swap


def _collateral(X: Any, rows: Array, donor: Array, band: Band, sfreq: float, size: int) -> float:
    """How much one swap disturbs the other frequencies: the largest ratio, over channels and 4 Hz slices outside the
    band, of the amplitude of the change to the amplitude of the recording.

    Both spectra are zero-padded and not windowed, so what happens at the window edge counts, as it does for a model.
    """
    n = 4 * np.shape(X)[-1]
    size = max(1, min(size, PIECE // int(np.prod(np.shape(X)[1:]))))
    change: Any = 0.0
    original: Any = 0.0
    for i in range(0, len(rows), size):
        x = _load(X, rows[i:i + size])
        delta = band.extract(_load(X, donor[i:i + size]), sfreq) - band.extract(x, sfreq)
        change = change + (np.abs(np.fft.rfft(delta, n)) ** 2).sum(axis=0)
        original = original + (np.abs(np.fft.rfft(x - x.mean(axis=-1, keepdims=True), n)) ** 2).sum(axis=0)
    freqs = np.fft.rfftfreq(n, 1 / sfreq)
    outside = (freqs < band.lo - GUARD_HZ) | (freqs > band.hi + GUARD_HZ)
    worst = 0.0
    for start in np.arange(1.0, sfreq / 2, SLICE_HZ):
        part = outside & (freqs >= start) & (freqs < start + SLICE_HZ)
        c, o = change[:, part].sum(axis=1), original[:, part].sum(axis=1)
        worst = max(worst, float(np.sqrt(np.divide(c, o, out=np.zeros_like(c), where=o > 0)).max()))
    return worst


def _load(X: Any, rows: Array) -> Array:
    x = np.asarray(X[rows])
    if not np.isfinite(x).all():
        raise WindowsInvalid("X_test has NaN or infinite values")
    return x


def _batch_labels(labels: Any, n: int) -> Array:
    out = np.asarray(labels)
    if out.shape != (n,):
        raise WindowsInvalid(f"predict must return one label per window: got shape {out.shape} for {n} windows. "
                             f"{ARGMAX}")
    return out


def _validate(X: Any, n: int, sfreq: float, nuisances: Sequence[Band | Channels],
              ch_names: Sequence[str] | None) -> list[tuple[Band | Channels, list[int]]]:
    if not hasattr(X, "shape"):
        raise WindowsInvalid(f"X_test must be an array, got {type(X).__name__}; use np.stack")
    shape = np.shape(X)
    if len(shape) != 3:
        raise WindowsInvalid(f"X_test must have the shape (windows, channels, times), got {shape}")
    if shape[0] != n:
        raise WindowsInvalid(f"X_test has {shape[0]} windows for {n} test rows")
    if ch_names is not None and len(ch_names) != shape[1]:
        raise WindowsInvalid(f"{len(ch_names)} ch_names for {shape[1]} channels")
    if len(nuisances) == 0:
        raise WindowsInvalid("no nuisances to check, e.g. nuisances=[Band(65, 95)]")
    out: list[tuple[Band | Channels, list[int]]] = []
    for part in nuisances:
        columns: list[int] = []
        if isinstance(part, Band):
            kind = _load(X, np.array([0])).dtype
            if not np.issubdtype(kind, np.floating):
                raise WindowsInvalid(f"a band swap needs floating-point X_test, got {kind}; use "
                                     "X_test.astype('float32')")
            if not 0 <= part.lo < part.hi <= sfreq / 2:
                raise WindowsInvalid(f"band {part} must lie between 0 and {sfreq / 2:g} Hz")
            freqs = np.fft.rfftfreq(shape[2], 1 / sfreq)
            if not ((freqs >= part.lo) & (freqs <= part.hi)).any():
                raise WindowsInvalid(f"band {part} holds no frequency that windows of {shape[2]} samples resolve")
        else:
            if len(part.channels) == 0:
                raise WindowsInvalid("no channels in Channels([])")
            for c in part.channels:
                if isinstance(c, str):
                    if ch_names is None:
                        raise WindowsInvalid(f"pass ch_names to select channel {c!r} by name")
                    if c not in ch_names:
                        raise WindowsInvalid(f"no channel {c!r} in ch_names")
                    if list(ch_names).count(c) > 1:
                        raise WindowsInvalid(f"ch_names has {str(c)!r} twice or more; select it by position")
                    columns.append(list(ch_names).index(c))
                elif 0 <= c < shape[1]:
                    columns.append(int(c))
                else:
                    raise WindowsInvalid(f"channel {c} is outside 0..{shape[1] - 1}")
        out.append((part, columns))
    return out
