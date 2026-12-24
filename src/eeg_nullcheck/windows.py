"""Windows: where every example of an evaluation came from (docs/V3_ARCHITECTURE.md §3.2).

One row per window. `recording` names one continuous sample axis; `start` and `stop` are a half-open interval on it.
No framework is imported here: the adapters read the objects the caller passes in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from eeg_nullcheck.errors import WindowsInvalid

COLUMNS = ("y", "subject", "recording", "start", "stop", "session", "run")


@dataclass(frozen=True)
class Windows:
    """The window table. Build it with `from_columns`, `from_mne` or `from_braindecode`, which validate it."""

    table: pd.DataFrame
    sfreq: float | None = None  # rate of start/stop, only used to print gaps in seconds

    def __len__(self) -> int:
        return len(self.table)

    @property
    def y(self) -> np.ndarray[Any, Any]:
        return self.table["y"].to_numpy()

    @classmethod
    def from_columns(cls, *, y: Any, subject: Any, recording: Any, start: Any = None, stop: Any = None,
                     session: Any = None, run: Any = None, sfreq: float | None = None) -> Windows:
        """One value per window in each column. Leave out a column you do not have: checks that need it say so."""
        given = dict(zip(COLUMNS, (y, subject, recording, start, stop, session, run), strict=True))
        columns = {name: np.array(np.asarray(values)) for name, values in given.items() if values is not None}
        n = len(columns["y"])
        if n == 0:
            raise WindowsInvalid("no windows")
        for name, values in columns.items():
            if values.ndim != 1:
                raise WindowsInvalid(f"{name} must have one value per window, got shape {values.shape}")
            if len(values) != n:
                raise WindowsInvalid(f"{name} has {len(values)} rows, y has {n}")
            if values.dtype.kind in "OU":
                _check_text(np.array(given[name], dtype=object), name)
            elif pd.isna(values).any():
                raise WindowsInvalid(f"{name} has missing values, first at row {int(pd.isna(values).argmax())}")
        if ("start" in columns) != ("stop" in columns):
            raise WindowsInvalid("start and stop must be given together")
        if "start" in columns:
            for name in ("start", "stop"):
                columns[name] = _whole(columns[name], name)
            bad = columns["stop"] <= columns["start"]
            if bad.any():
                raise WindowsInvalid(f"stop must be greater than start (half-open), first at row {bad.argmax()}")
        if sfreq is not None and not sfreq > 0:
            raise WindowsInvalid(f"sfreq must be positive, got {sfreq}")
        table = pd.DataFrame(columns)
        for name in ("subject", "session", "run"):
            if name in table:
                shared = table.groupby("recording")[name].nunique()
                if (shared > 1).any():
                    raise WindowsInvalid(f"recording {shared.idxmax()!r} has more than one {name}. Recording ids must "
                                         "be unique across the dataset, e.g. subject/session/run")
        return cls(table, float(sfreq) if sfreq is not None else None)

    @classmethod
    def from_mne(cls, epochs: Any, *, recording: str, subject: str = "subject", session: str | None = None,
                 run: str | None = None, y: str | None = None) -> Windows:
        """From `mne.Epochs` with metadata. `recording`, `subject`, `session`, `run` and `y` are metadata columns.

        `session` and `run` are read from columns of that name if they exist; `y` defaults to the event codes.
        Positions come from `epochs.events`. Cut each recording into one Epochs object before `concatenate_epochs`,
        which shifts the events of every object it joins: with two objects from one recording, their overlaps would
        not be seen. Use `from_columns` with the original positions in that case.
        """
        if epochs.metadata is None:
            raise WindowsInvalid("epochs.metadata is None; it must hold the recording and subject columns")
        rate = getattr(epochs, "_raw_sfreq", None)  # event positions keep this rate after decimate() or resample()
        if rate is None:
            raise WindowsInvalid("these epochs do not record the sampling rate of their events; use from_columns")
        md = epochs.metadata.reset_index(drop=True)
        start = epochs.events[:, 0] + round(float(epochs.times[0] * rate))
        length = round(float((epochs.times[-1] - epochs.times[0]) * rate)) + 1
        return cls.from_columns(y=epochs.events[:, 2] if y is None else _column(md, y), subject=_column(md, subject),
                                recording=_column(md, recording), start=start, stop=start + length,
                                session=_optional(md, session, "session"), run=_optional(md, run, "run"), sfreq=rate)

    @classmethod
    def from_braindecode(cls, dataset: Any, *, recording: str = "i_dataset", subject: str = "subject",
                         session: str | None = None, run: str | None = None, y: str = "target",
                         sfreq: float | None = None) -> Windows:
        """From a windowed braindecode `BaseConcatDataset`; the names are columns of its `get_metadata()`.

        Pass the full dataset and index it with `Subset.indices`: braindecode renumbers recordings in a derived one.
        """
        if not hasattr(dataset, "get_metadata"):
            raise WindowsInvalid(f"{type(dataset).__name__} has no get_metadata(). Pass the full dataset, and use "
                                 "subset.indices as the split")
        md = dataset.get_metadata().reset_index(drop=True)
        # Despite their names, these two are positions in the recording (tests_torch/test_braindecode_adapter.py).
        return cls.from_columns(y=_column(md, y), subject=_column(md, subject), recording=_column(md, recording),
                                start=_column(md, "i_start_in_trial"), stop=_column(md, "i_stop_in_trial"),
                                session=_optional(md, session, "session"), run=_optional(md, run, "run"), sfreq=sfreq)


def _check_text(values: np.ndarray[Any, Any], name: str) -> None:
    """`values` before NumPy turns a mixed list into text: 1 and "1" would be two people, and nan a person "nan"."""
    if pd.isna(values).any():
        raise WindowsInvalid(f"{name} has missing values, first at row {int(pd.isna(values).argmax())}")
    text = np.array([isinstance(v, str) for v in values])
    if text.any() and not text.all():
        raise WindowsInvalid(f"{name} mixes text and numbers: {values[text][0]!r} at row {text.argmax()}, "
                             f"{values[~text][0]!r} at row {text.argmin()}. Use one type, so that equal ids are equal")
    empty = np.array([isinstance(v, str) and not v.strip() for v in values])
    if empty.any():
        raise WindowsInvalid(f"{name} has empty text, first at row {empty.argmax()}")


def _whole(values: np.ndarray[Any, Any], name: str) -> np.ndarray[Any, np.dtype[np.int64]]:
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all() or (values != np.floor(values)).any():
        raise WindowsInvalid(f"{name} must hold whole sample numbers")
    return values.astype(np.int64)


def _column(frame: pd.DataFrame, name: str) -> pd.Series[Any]:
    if name not in frame:
        raise WindowsInvalid(f"no metadata column {name!r}; found {list(frame.columns)}")
    return frame[name]


def _optional(frame: pd.DataFrame, name: str | None, default: str) -> pd.Series[Any] | None:
    """A named column must exist. The default one may be absent or empty (e.g. BIDS files without a run entity)."""
    if name is not None:
        return _column(frame, name)
    return frame[default] if default in frame and frame[default].notna().any() else None
