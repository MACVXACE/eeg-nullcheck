"""from_epochs: an AuditDataset from mne.Epochs (SPEC §2.1, NC-38).

Time 0 of the epochs is taken as the cue. The task window and the P5 pre-cue window are sliced from each
epoch by sample index, then go through the same locked epoch-local processing as every other builder
(builders.arrays.assemble). NullCheck cannot verify how the epochs were filtered before epoching (SPEC §2.1
caveat): the provenance says so and records MNE's stated high-pass/low-pass and baseline. MNE's own
filter/resample methods are never called.
"""

from __future__ import annotations

from typing import Any

import mne
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from eeg_nullcheck.builders.arrays import USER_PROCESSING, assemble, per_epoch
from eeg_nullcheck.config import locked
from eeg_nullcheck.container import AuditDataset
from eeg_nullcheck.errors import ContainerInvalid, LineFreqUnknown


def window_indices(tmin: float, sfreq: float, n_times: int, window: tuple[float, float] | None
                   ) -> tuple[int, int]:
    """(start, length) in samples of `window` (s, relative to time 0) inside an epoch starting at `tmin`.

    None means [max(tmin, 0), end of epoch]. Raises ContainerInvalid if the window is empty or not inside the
    epoch; it is never padded or truncated."""
    end = tmin + n_times / sfreq
    if window is None:
        start = round((max(tmin, 0.0) - tmin) * sfreq)
        length = n_times - start
    else:
        w0, w1 = float(window[0]), float(window[1])
        if not w1 > w0:
            raise ContainerInvalid(f"window {window} must have end > start")
        start, length = round((w0 - tmin) * sfreq), round((w1 - w0) * sfreq)
    if length <= 0 or start < 0 or start + length > n_times:
        raise ContainerInvalid(f"window {window} is not inside the epochs ({tmin:.4f} s to {end:.4f} s)")
    return start, length


def _column_or_array(epochs: mne.BaseEpochs, value: str | ArrayLike | None, name: str) -> ArrayLike | None:
    if value is None or not isinstance(value, str):
        return value
    md = epochs.metadata
    if md is None or value not in md.columns:
        cols = [] if md is None else list(md.columns)
        raise ContainerInvalid(f"{name}={value!r} is not a column of epochs.metadata (columns: {cols}); pass a "
                               "column name or one value per epoch")
    col: NDArray[Any] = md[value].to_numpy()
    return col


def _labels(epochs: mne.BaseEpochs, labels: str | ArrayLike) -> NDArray[Any]:
    if isinstance(labels, str) and labels == "event":
        inv: dict[int, str] = {int(v): str(k) for k, v in epochs.event_id.items()}
        codes = epochs.events[:, 2]
        unknown = sorted({int(c) for c in codes} - set(inv))
        if unknown:
            raise ContainerInvalid(f"event codes {unknown} have no name in epochs.event_id")
        return np.array([inv[int(c)] for c in codes], dtype=object)
    if isinstance(labels, str):
        col = _column_or_array(epochs, labels, "labels")
        return np.asarray(col)
    return np.asarray(labels)


def from_epochs(epochs: mne.BaseEpochs, labels: str | ArrayLike = "event", subject: str | ArrayLike = "subject",
                session: str | ArrayLike | None = None, run: str | ArrayLike | None = None,
                label_scope: str = "auto", task_window: tuple[float, float] | None = None,
                pre_window: tuple[float, float] | None = (-1.5, -0.2),
                line_freq: float | None = None) -> AuditDataset:
    """Build an AuditDataset from mne.Epochs whose time 0 is the cue (SPEC §2.1).

    labels: "event" (epochs.events + event_id), a metadata column name, or one label per epoch.
    subject / session / run: a metadata column name, one value per epoch, or None (session/run only).
    task_window: (tmin, tmax) s for the decoder; default [max(tmin, 0), end of epoch].
    pre_window: the locked P5 window cue + [-1.5, -0.2] s, used only if the epochs span it; None disables P5.
    line_freq: required if epochs.info["line_freq"] is None; must agree with it otherwise.
    Trial order within a run comes from the epoch event samples when `run` is given; otherwise it is
    unknown and P4 reports "trial order unknown".
    """
    if not isinstance(epochs, mne.BaseEpochs):
        raise ContainerInvalid(f"from_epochs needs mne.Epochs, got {type(epochs).__name__}")
    info = epochs.info
    sf = float(info["sfreq"])
    info_lf = info.get("line_freq")
    if line_freq is None and info_lf is None:
        raise LineFreqUnknown("epochs.info['line_freq'] is None; pass line_freq=50 or line_freq=60")
    if line_freq is not None and info_lf is not None and float(line_freq) != float(info_lf):
        raise LineFreqUnknown(f"line_freq={line_freq} disagrees with epochs.info['line_freq']={info_lf}")
    lf = float(line_freq if line_freq is not None else info_lf)

    eeg_picks = mne.pick_types(info, eeg=True, exclude="bads")
    if len(eeg_picks) == 0:
        raise ContainerInvalid("epochs have no good EEG channels")
    n_times = len(epochs.times)
    tmin = float(epochs.times[0])
    t0, tl = window_indices(tmin, sf, n_times, task_window)

    locked_pre = tuple(float(v) for v in locked()["signal"]["pre_window_s"])
    pre_slice: tuple[int, int] | None = None
    pre_note = "disabled (pre_window=None)"
    if pre_window is not None:
        if len(pre_window) != 2 or any(abs(float(a) - b) > 1e-9 for a, b in zip(pre_window, locked_pre, strict=True)):
            raise ContainerInvalid(f"pre_window must be the locked P5 window {list(locked_pre)} or None, got "
                                   f"{list(pre_window)}")
        try:
            pre_slice = window_indices(tmin, sf, n_times, (locked_pre[0], locked_pre[1]))
            pre_note = f"cue + {list(locked_pre)} s, sliced from each epoch"
        except ContainerInvalid:
            pre_note = f"not available: epochs start at {tmin:.4f} s, after the P5 window start {locked_pre[0]} s"

    data = epochs.get_data(picks=eeg_picks, copy=True)
    aux: dict[str, NDArray[np.float64]] = {}
    aux_names: dict[str, list[str]] = {}
    for kind in ("eog", "emg"):
        picks = mne.pick_types(info, eeg=False, eog=kind == "eog", emg=kind == "emg", exclude="bads")
        if len(picks):
            aux[kind] = epochs.get_data(picks=picks, copy=True)[:, :, t0:t0 + tl]
            aux_names[kind] = [epochs.ch_names[i] for i in picks]

    subj = _column_or_array(epochs, subject, "subject")
    if subj is None:
        raise ContainerInvalid("subject is required (metadata column name or one value per epoch)")
    sess = _column_or_array(epochs, session, "session")
    runs = _column_or_array(epochs, run, "run")
    n = len(epochs)
    trial_index = None
    if runs is not None:
        key = pd.DataFrame({"s": per_epoch(subj, n, "subject", None).astype(str),
                            "e": per_epoch(sess, n, "session", "0").astype(str),
                            "r": per_epoch(runs, n, "run", "0").astype(str), "sample": epochs.events[:, 0]})
        if key.duplicated(["s", "e", "r", "sample"]).any():
            raise ContainerInvalid("two epochs of the same run share an event sample; trial order is ambiguous")
        trial_index = key.groupby(["s", "e", "r"])["sample"].rank(method="first").astype(np.int64).to_numpy() - 1

    prov = {
        "builder": "epochs", "processing": USER_PROCESSING, "epochs_tmin": tmin,
        "task_window_s": [round(t0 / sf + tmin, 6), round((t0 + tl) / sf + tmin, 6)], "pre_window": pre_note,
        "stated_highpass_hz": float(info["highpass"]), "stated_lowpass_hz": float(info["lowpass"]),
        "baseline": None if epochs.baseline is None else [None if b is None else float(b) for b in epochs.baseline],
        "line_freq_source": "argument" if line_freq is not None else "epochs.info",
        "excluded_bad_channels": list(info["bads"]),
    }
    return assemble(
        data[:, :, t0:t0 + tl], _labels(epochs, labels), sf, [epochs.ch_names[i] for i in eeg_picks], subj, sess,
        runs, trial_index, aux, aux_names,
        None if pre_slice is None else data[:, :, pre_slice[0]:pre_slice[0] + pre_slice[1]], lf, label_scope,
        epochs.events[:, 0], prov)
