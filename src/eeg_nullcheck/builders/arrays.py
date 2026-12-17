"""from_arrays: an AuditDataset from user NumPy epochs (SPEC §2.1, NC-38).

The arrays are epochs the user already cut (filtering history unknown to NullCheck). Each epoch is run
through the locked epoch-local container processing (demean -> resample_poly(padtype="line") -> notch;
dsp.prepare_epoch), so the container is identical in form to the MOABB/BIDS builders. Nothing is guessed:
unknown trial order stays -1 (P4 then reports "trial order unknown"), an unknown line frequency raises
NC-E007, and invalid pre-cue windows must be all-NaN (NC-20).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import mne
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from eeg_nullcheck.builders.bids import MIN_SUBJECTS_PER_CLASS
from eeg_nullcheck.config import locked
from eeg_nullcheck.container import AuditDataset, LabelScope, infer_label_scope
from eeg_nullcheck.dsp import prepare_epoch, resample_factors
from eeg_nullcheck.errors import ContainerInvalid, LineFreqUnknown, TooFewSubjectsPerClass

USER_PROCESSING = ("user-supplied epochs (filtering history unverified) -> demean -> resample_poly(padtype=line) "
                   "-> notch; epoch-local")


def per_epoch(values: ArrayLike | None, n: int, name: str, default: Any) -> NDArray[Any]:
    if values is None:
        return np.full(n, default, dtype=object)
    arr = np.asarray(values)
    if arr.ndim != 1 or len(arr) != n:
        raise ContainerInvalid(f"{name} must be 1-D with one value per epoch ({n}), got shape {arr.shape}")
    if pd.isna(pd.Series(arr)).any():
        raise ContainerInvalid(f"{name} contains missing values")
    return arr


def _epochs3d(X: ArrayLike, name: str) -> NDArray[np.float64]:
    arr = np.asarray(X)
    if arr.ndim != 3:
        raise ContainerInvalid(f"{name} must be (n_epochs, n_channels, n_times), got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.floating) and not np.issubdtype(arr.dtype, np.integer):
        raise ContainerInvalid(f"{name} must be real numeric, got dtype {arr.dtype}")
    return np.asarray(arr, dtype=np.float64)


def _prepare(X: NDArray[np.float64], sfreq: float, line_freq: float) -> NDArray[np.float64]:
    return np.stack([prepare_epoch(x, sfreq, line_freq) for x in X])


def assemble(X: ArrayLike, y: ArrayLike, sfreq: float, ch_names: Sequence[str], subject: ArrayLike,
             session: ArrayLike | None, run: ArrayLike | None, trial_index: ArrayLike | None,
             aux: Mapping[str, ArrayLike] | None, aux_ch_names: Mapping[str, Sequence[str]] | None,
             X_pre: ArrayLike | None, line_freq: float | None, label_scope: str,
             cue_sample: ArrayLike | None, provenance: dict[str, Any]) -> AuditDataset:
    """Validate user epochs and build the container (shared by from_arrays and from_epochs)."""
    eeg_native = _epochs3d(X, "X")
    n = eeg_native.shape[0]
    if n == 0:
        raise ContainerInvalid("X has no epochs")
    if not np.all(np.isfinite(eeg_native)):
        bad = np.flatnonzero(~np.isfinite(eeg_native).all(axis=(1, 2)))
        raise ContainerInvalid(f"X has non-finite values in {len(bad)} epoch(s), first {bad[:5].tolist()}")
    sf = float(sfreq)
    if not np.isfinite(sf) or sf <= 0:
        raise ContainerInvalid(f"sfreq must be a positive number, got {sfreq!r}")
    resample_factors(sf)  # NC-E008 if 250 Hz is not reachable
    names = [str(c) for c in ch_names]
    if len(names) != eeg_native.shape[1] or len(set(names)) != len(names):
        raise ContainerInvalid(f"ch_names must be {eeg_native.shape[1]} unique names, got {len(names)} "
                               f"({len(set(names))} unique)")
    if line_freq is None:
        raise LineFreqUnknown("line_freq is unknown; pass line_freq=50 or line_freq=60 (mains frequency where the "
                              "data were recorded)")
    lf = float(line_freq)
    if lf not in (50.0, 60.0):
        raise LineFreqUnknown(f"line_freq must be 50 or 60 Hz, got {line_freq!r}")
    if label_scope not in ("auto", "trial", "subject"):
        raise ContainerInvalid(f"label_scope must be 'auto', 'trial' or 'subject', got {label_scope!r}")

    labels = per_epoch(y, n, "y", None)
    if len(pd.unique(pd.Series(labels))) < 2:
        raise ContainerInvalid(f"y needs at least two classes, got {pd.unique(pd.Series(labels)).tolist()}")
    subj = per_epoch(subject, n, "subject", None)
    sess = per_epoch(session, n, "session", "0").astype(str)
    runs = per_epoch(run, n, "run", "0").astype(str)
    if trial_index is None:
        tri = np.full(n, -1, dtype=np.int64)
    else:
        raw_tri = per_epoch(trial_index, n, "trial_index", -1)
        if not np.issubdtype(raw_tri.dtype, np.integer) or (raw_tri < 0).any():
            raise ContainerInvalid("trial_index must be non-negative integers")
        tri = raw_tri.astype(np.int64)
        key = pd.DataFrame({"s": subj.astype(str), "e": sess, "r": runs, "t": tri})
        if key.duplicated().any():
            raise ContainerInvalid("trial_index repeats within a (subject, session, run)")
    cue = np.full(n, -1, dtype=np.int64) if cue_sample is None else np.asarray(cue_sample, dtype=np.int64)

    inferred = infer_label_scope(labels, subj)
    if label_scope == "subject" and inferred != "subject":
        raise ContainerInvalid("label_scope='subject' requested but labels vary within a subject")
    scope = inferred if label_scope == "auto" else label_scope
    if scope == "subject":
        per_class = pd.DataFrame({"y": labels, "s": subj}).drop_duplicates().groupby("y")["s"].nunique()
        if int(per_class.min()) < MIN_SUBJECTS_PER_CLASS:
            raise TooFewSubjectsPerClass(f"subject-level labels need >= {MIN_SUBJECTS_PER_CLASS} subjects per "
                                         f"class; got {per_class.to_dict()}")

    aux_out: dict[str, NDArray[np.float64]] = {}
    aux_names: dict[str, list[str]] = {}
    for kind, arr in (aux or {}).items():
        if kind not in ("eog", "emg"):
            raise ContainerInvalid(f"aux keys must be 'eog' or 'emg', got {kind!r}")
        a = _epochs3d(arr, f"aux[{kind!r}]")
        if a.shape[0] != n or a.shape[2] != eeg_native.shape[2]:
            raise ContainerInvalid(f"aux[{kind!r}] must be ({n}, k, {eeg_native.shape[2]}), got {a.shape}")
        if not np.all(np.isfinite(a)):
            raise ContainerInvalid(f"aux[{kind!r}] has non-finite values")
        given = list((aux_ch_names or {}).get(kind, []))
        aux_names[kind] = [str(c) for c in given] if given else [f"{kind.upper()}{i + 1}" for i in range(a.shape[1])]
        if len(aux_names[kind]) != a.shape[1]:
            raise ContainerInvalid(f"aux_ch_names[{kind!r}] has {len(aux_names[kind])} names for {a.shape[1]} "
                                   "channels")
        aux_out[kind] = _prepare(a, sf, lf)

    eeg_pre = pre_valid = None
    if X_pre is not None:
        pre = _epochs3d(X_pre, "X_pre")
        pw0, pw1 = (float(v) for v in locked()["signal"]["pre_window_s"])
        want = round((pw1 - pw0) * sf)
        if pre.shape[:2] != eeg_native.shape[:2] or pre.shape[2] != want:
            raise ContainerInvalid(f"X_pre must be ({n}, {eeg_native.shape[1]}, {want}): the locked P5 window "
                                   f"cue + [{pw0}, {pw1}] s at {sf} Hz; got {pre.shape}")
        finite = np.isfinite(pre)
        pre_valid = finite.all(axis=(1, 2))
        partial = ~pre_valid & finite.any(axis=(1, 2))
        if partial.any():
            raise ContainerInvalid(f"X_pre epochs {np.flatnonzero(partial)[:5].tolist()} are partly NaN; an invalid "
                                   "pre-window must be entirely NaN (NC-20)")
        up, down = resample_factors(sf)
        eeg_pre = np.full((n, pre.shape[1], -(-want * up // down)), np.nan)
        if pre_valid.any():
            eeg_pre[pre_valid] = _prepare(pre[pre_valid], sf, lf)

    meta = pd.DataFrame({"subject": subj, "session": sess, "run": runs, "trial_index_in_run": tri,
                         "cue_sample": cue, "source": provenance.get("builder", "arrays"), "sfreq_native": sf})
    prov = {**provenance, "mne_version": mne.__version__, "sfreq_native": sf, "line_freq": lf,
            "trial_order": "given" if trial_index is not None else "unknown (P4 skipped; honest within-session "
                                                                     "blocks follow input order)",
            "source_sha256": provenance.get("source_sha256", {})}
    return AuditDataset(
        eeg=_prepare(eeg_native, sf, lf), y=labels, meta=meta, ch_names=names, line_freq=lf, aux=aux_out,
        aux_ch_names=aux_names, eeg_pre=eeg_pre, pre_valid=pre_valid,
        label_scope_override=None if label_scope == "auto" else _scope(label_scope), provenance=prov,
    )


def _scope(s: str) -> LabelScope:
    return "subject" if s == "subject" else "trial"


def from_arrays(X: ArrayLike, y: ArrayLike, sfreq: float, ch_names: Sequence[str], subject: ArrayLike,
                session: ArrayLike | None = None, run: ArrayLike | None = None,
                trial_index: ArrayLike | None = None, aux: Mapping[str, ArrayLike] | None = None,
                X_pre: ArrayLike | None = None, line_freq: float | None = None,
                label_scope: str = "auto") -> AuditDataset:
    """Build an AuditDataset from NumPy epochs (SPEC §2.1).

    X: (n_epochs, n_eeg, n_times) volts at `sfreq`, the task window of each epoch.
    y, subject, session, run, trial_index: one value per epoch (session/run default to one session/run;
        trial_index = position of the trial within its run, or None if unknown).
    aux: {"eog": (n, k, n_times), "emg": (n, m, n_times)}; channels are named EOG1.., EMG1...
    X_pre: (n, n_eeg, round(1.3 * sfreq)) pre-cue windows (cue + [-1.5, -0.2] s); an epoch whose window is
        unavailable must be entirely NaN.
    line_freq: 50 or 60 (required). label_scope: "auto" | "trial" | "subject".
    """
    return assemble(X, y, sfreq, ch_names, subject, session, run, trial_index, aux, None, X_pre,
                    line_freq, label_scope, None, {"builder": "arrays", "processing": USER_PROCESSING})
