"""AuditDataset: the single container every probe reads (SPEC §2.2). LOCKED at Gate 2."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from eeg_nullcheck.config import locked
from eeg_nullcheck.errors import ContainerInvalid, LineFreqUnknown

LabelScope = Literal["trial", "subject"]
META_COLUMNS = ("subject", "session", "run", "trial_index_in_run", "cue_sample", "source")


def infer_label_scope(y: NDArray[Any], subject: NDArray[Any]) -> LabelScope:
    """'subject' if the label is constant within every subject, else 'trial' (SPEC §3.1)."""
    df = pd.DataFrame({"y": y, "s": subject})
    return "subject" if bool((df.groupby("s")["y"].nunique() == 1).all()) else "trial"


@dataclass(frozen=True)
class AuditDataset:
    """Broadband, epoch-local-processed EEG + auxiliary channels + labels + metadata.

    eeg:       (n, n_eeg, n_task) float64 volts at 250 Hz; epoch-local notch only, no band-pass.
    aux:       {"eog": (n, k, n_task), "emg": (n, m, n_task)}; a key is absent if that type is absent.
    eeg_pre:   (n, n_eeg, n_pre) P5 windows, or None.
    pre_valid: (n,) bool, or None when eeg_pre is None.
    """

    eeg: NDArray[np.float64]
    y: NDArray[Any]
    meta: pd.DataFrame
    ch_names: list[str]
    line_freq: float
    aux: dict[str, NDArray[np.float64]] = field(default_factory=dict)
    aux_ch_names: dict[str, list[str]] = field(default_factory=dict)
    eeg_pre: NDArray[np.float64] | None = None
    pre_valid: NDArray[np.bool_] | None = None
    label_scope_override: LabelScope | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    sfreq: float = 250.0

    def __post_init__(self) -> None:
        n = self.eeg.shape[0]
        if self.eeg.ndim != 3 or self.eeg.dtype != np.float64:
            raise ContainerInvalid(f"eeg must be float64 (n, ch, t), got {self.eeg.dtype} {self.eeg.shape}")
        if self.sfreq != float(locked()["signal"]["sfreq"]):
            raise ContainerInvalid(f"sfreq must be {locked()['signal']['sfreq']}, got {self.sfreq}")
        if len(self.y) != n or len(self.meta) != n:
            raise ContainerInvalid(f"len(y)={len(self.y)}, len(meta)={len(self.meta)}, n_epochs={n}")
        missing = [c for c in META_COLUMNS if c not in self.meta.columns]
        if missing:
            raise ContainerInvalid(f"meta lacks columns {missing}")
        if len(self.ch_names) != self.eeg.shape[1]:
            raise ContainerInvalid("ch_names length != n_eeg channels")
        if self.line_freq not in (50.0, 60.0):
            raise LineFreqUnknown(f"line_freq must be 50 or 60 Hz, got {self.line_freq!r}")
        if not np.all(np.isfinite(self.eeg)):
            raise ContainerInvalid("eeg contains non-finite values")
        for kind, arr in self.aux.items():
            if kind not in ("eog", "emg"):
                raise ContainerInvalid(f"aux key must be 'eog' or 'emg', got {kind!r}")
            if arr.shape[0] != n or arr.shape[2] != self.eeg.shape[2] or arr.dtype != np.float64:
                raise ContainerInvalid(f"aux[{kind}] shape/dtype mismatch: {arr.shape} {arr.dtype}")
            if len(self.aux_ch_names.get(kind, [])) != arr.shape[1]:
                raise ContainerInvalid(f"aux_ch_names[{kind}] length mismatch")
        if (self.eeg_pre is None) != (self.pre_valid is None):
            raise ContainerInvalid("eeg_pre and pre_valid must both be set or both be None")
        if self.eeg_pre is not None and self.pre_valid is not None:
            if self.eeg_pre.shape[:2] != self.eeg.shape[:2] or self.eeg_pre.dtype != np.float64:
                raise ContainerInvalid(f"eeg_pre shape/dtype mismatch: {self.eeg_pre.shape}")
            if self.pre_valid.shape != (n,) or self.pre_valid.dtype != np.bool_:
                raise ContainerInvalid("pre_valid must be bool (n,)")
            if not np.all(np.isfinite(self.eeg_pre[self.pre_valid])):
                raise ContainerInvalid("eeg_pre has non-finite values in valid windows")
            if not np.all(np.isnan(self.eeg_pre[~self.pre_valid])):
                raise ContainerInvalid("invalid pre-windows must be all-NaN (never substitute data)")
        if self.label_scope_override == "subject" and self.inferred_label_scope != "subject":
            raise ContainerInvalid("label_scope='subject' requested but labels vary within a subject")

    @property
    def n_epochs(self) -> int:
        return int(self.eeg.shape[0])

    @property
    def subject(self) -> NDArray[Any]:
        return np.asarray(self.meta["subject"].to_numpy())

    @property
    def run_key(self) -> NDArray[Any]:
        """Unique run identifier: subject / session / run."""
        m = self.meta
        return np.asarray((m["subject"].astype(str) + "/" + m["session"].astype(str) + "/"
                           + m["run"].astype(str)).to_numpy())

    @property
    def inferred_label_scope(self) -> LabelScope:
        return infer_label_scope(np.asarray(self.y), self.subject)

    @property
    def label_scope(self) -> LabelScope:
        return self.label_scope_override or self.inferred_label_scope

    @property
    def classes(self) -> list[Any]:
        return sorted(pd.unique(pd.Series(self.y)).tolist())

    def subset(self, idx: NDArray[np.int64]) -> AuditDataset:
        """Epoch subset (e.g. one subject); metadata index is reset, provenance kept."""
        return replace(
            self, eeg=self.eeg[idx], y=np.asarray(self.y)[idx], meta=self.meta.iloc[idx].reset_index(drop=True),
            aux={k: v[idx] for k, v in self.aux.items()},
            eeg_pre=None if self.eeg_pre is None else self.eeg_pre[idx],
            pre_valid=None if self.pre_valid is None else self.pre_valid[idx],
        )

    def _sessions_per_subject(self) -> dict[str, float]:
        """min/mean/max sessions per subject (JSON-safe: never NaN; Gate-1 review item G1-03)."""
        n = self.meta.groupby("subject")["session"].nunique()
        return {"min": float(n.min()), "mean": float(n.mean()), "max": float(n.max())}

    def summary(self) -> dict[str, Any]:
        """Plain-dict description for RUNLOG / the report header."""
        counts = pd.Series(self.y).value_counts().sort_index()
        return {
            "n_epochs": self.n_epochs,
            "n_subjects": int(self.meta["subject"].nunique()),
            "n_eeg": int(self.eeg.shape[1]),
            "n_task_samples": int(self.eeg.shape[2]),
            "n_pre_samples": None if self.eeg_pre is None else int(self.eeg_pre.shape[2]),
            "pre_valid_fraction": None if self.pre_valid is None else float(self.pre_valid.mean()),
            "aux": {k: list(v) for k, v in self.aux_ch_names.items()},
            "line_freq": self.line_freq,
            "label_scope": self.label_scope,
            "class_counts": {str(k): int(v) for k, v in counts.items()},
            "sessions_per_subject": self._sessions_per_subject(),
        }
