"""BIDS builder (SPEC §2.3): any dataset mne_bids.read_raw_bids can read; verified on ds004504.

Subject-level labels from participants.tsv; non-overlapping segments from recording start.
Nothing is filtered on continuous data. Numbered errors NC-E001..E007, E010.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mne
import mne_bids
import numpy as np
import pandas as pd

from eeg_nullcheck.builders._common import sha256_file, slice_and_prepare
from eeg_nullcheck.config import locked
from eeg_nullcheck.container import AuditDataset
from eeg_nullcheck.errors import (
    BidsReadFailed,
    ChannelIntersectionTooSmall,
    ClassValuesMissing,
    ContainerInvalid,
    LabelColumnMissing,
    LineFreqUnknown,
    ParticipantsFileMissing,
    TaskNotFound,
    TooFewSubjectsPerClass,
)

EEG_EXTENSIONS = [".set", ".edf", ".bdf", ".vhdr", ".fif"]
MIN_SUBJECTS_PER_CLASS = 5


def read_participants(root: Path, label_column: str, classes: Sequence[str]) -> pd.DataFrame:
    """Validate participants.tsv and return rows whose label is in `classes` (E001-E004)."""
    tsv = root / "participants.tsv"
    if not tsv.exists():
        raise ParticipantsFileMissing(f"expected {tsv}")
    part = pd.read_csv(tsv, sep="\t", dtype=str)
    if label_column not in part.columns:
        raise LabelColumnMissing(f"column {label_column!r} not in participants.tsv; "
                                 f"available: {list(part.columns)}")
    present = part[label_column].value_counts().to_dict()
    absent = [c for c in classes if c not in present]
    if absent:
        raise ClassValuesMissing(f"classes {absent} not found in {label_column!r}; present: {present}")
    sel = part[part[label_column].isin(classes)].copy()
    counts = sel[label_column].value_counts().to_dict()
    if min(counts.get(c, 0) for c in classes) < MIN_SUBJECTS_PER_CLASS:
        raise TooFewSubjectsPerClass(f"need >= {MIN_SUBJECTS_PER_CLASS} subjects per class; got {counts}")
    sel["sub"] = sel["participant_id"].str.removeprefix("sub-")
    return sel


def _bad_mask(raw: mne.io.BaseRaw, starts: np.ndarray[Any, Any], length: int) -> np.ndarray[Any, Any]:
    """True for segments overlapping any annotation whose description starts with 'bad'."""
    sf = float(raw.info["sfreq"])
    bad = np.zeros(len(starts), dtype=bool)
    for ann in raw.annotations:
        if not str(ann["description"]).lower().startswith("bad"):
            continue
        a0 = round((float(ann["onset"]) - raw.first_time) * sf)
        a1 = a0 + max(1, round(float(ann["duration"]) * sf))
        bad |= (starts < a1) & (starts + length > a0)
    return bad


def build_bids(root: str | Path, task: str, label_column: str, classes: Sequence[str],
               segment_s: float | None = None, line_freq: float | None = None,
               subjects: Sequence[str] | None = None) -> AuditDataset:
    """Build a subject-level-label AuditDataset from a BIDS EEG dataset."""
    root = Path(root).expanduser()
    cfg = locked()["signal"]
    seg_s = float(cfg["segment_s"]) if segment_s is None else float(segment_s)
    part = read_participants(root, label_column, classes)
    if subjects is not None:
        part = part[part["sub"].isin(list(subjects))]
        subset_counts = part[label_column].value_counts().to_dict()
        if min(subset_counts.get(c, 0) for c in classes) < MIN_SUBJECTS_PER_CLASS:
            raise TooFewSubjectsPerClass(f"subject subset leaves {subset_counts}")
    tasks_found = mne_bids.get_entity_vals(root, "task")
    if task not in tasks_found:
        raise TaskNotFound(f"task {task!r} not found; tasks present: {tasks_found}")

    raws: list[tuple[str, str, mne.io.BaseRaw, Path]] = []
    for sub, label in zip(part["sub"], part[label_column], strict=True):
        paths = mne_bids.find_matching_paths(root, subjects=sub, tasks=task, datatypes="eeg",
                                             suffixes="eeg", extensions=EEG_EXTENSIONS)
        if not paths:
            raise TaskNotFound(f"no EEG file for sub-{sub} task {task!r}")
        if len(paths) > 1:
            raise BidsReadFailed(f"sub-{sub}: {len(paths)} matching EEG files (sessions/runs) — v1.0 "
                                 f"expects one per subject: {[str(p.fpath) for p in paths]}")
        bp = paths[0]
        try:
            raw = mne_bids.read_raw_bids(bp, verbose="ERROR")
        except Exception as exc:  # wrapped, never swallowed
            raise BidsReadFailed(f"{bp.fpath}: {type(exc).__name__}: {exc}") from exc
        raws.append((sub, str(label), raw, Path(bp.fpath)))

    eeg_sets = {sub: [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]
                for sub, _, raw, _ in raws}
    common = [c for c in next(iter(eeg_sets.values())) if all(c in v for v in eeg_sets.values())]
    keep_min = float(cfg["bids_channel_keep_min_fraction"])
    too_small = {s: len(v) for s, v in eeg_sets.items() if len(common) < keep_min * len(v)}
    if too_small:
        raise ChannelIntersectionTooSmall(f"common EEG channels = {len(common)}; per-subject counts "
                                          f"that would lose > {100 * (1 - keep_min):.0f}%: {too_small}")

    eeg_list: list[np.ndarray[Any, Any]] = []
    y_list: list[str] = []
    meta_rows: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}
    line_freqs: set[float] = set()
    for sub, label, raw, fpath in raws:
        lf = raw.info["line_freq"] if raw.info["line_freq"] is not None else line_freq
        if lf is None:
            raise LineFreqUnknown(f"sub-{sub}: no PowerLineFrequency in sidecar; pass line_freq=50 or 60")
        lf = float(lf)
        line_freqs.add(lf)
        sf = float(raw.info["sfreq"])
        seg_len = round(seg_s * sf)
        if abs(seg_len - seg_s * sf) > 1e-9:
            raise ContainerInvalid(f"segment_s={seg_s} is not an integer number of samples at {sf} Hz")
        n_seg = raw.n_times // seg_len
        starts = np.arange(n_seg, dtype=np.int64) * seg_len
        bad = _bad_mask(raw, starts, seg_len)
        starts = starts[~bad]
        data = raw.get_data(picks=common)
        eeg_list.append(slice_and_prepare(data, starts, seg_len, sf, lf))
        y_list.extend([label] * len(starts))
        for i, st in enumerate(starts):
            meta_rows.append({"subject": sub, "session": "1", "run": "1", "trial_index_in_run": i,
                              "cue_sample": -1, "segment_start_sample": int(st),
                              "n_bad_segments_dropped": int(bad.sum()), "sfreq_native": sf,
                              "source": f"bids:{fpath.name}"})
        hashes[str(fpath.relative_to(root))] = sha256_file(fpath)
        fdt = fpath.with_suffix(".fdt")
        if fdt.exists():
            hashes[str(fdt.relative_to(root))] = sha256_file(fdt)
    if len(line_freqs) != 1:
        raise LineFreqUnknown(f"mixed line frequencies across subjects: {sorted(line_freqs)}")

    return AuditDataset(
        eeg=np.concatenate(eeg_list),
        y=np.asarray(y_list),
        meta=pd.DataFrame(meta_rows),
        ch_names=common,
        line_freq=line_freqs.pop(),
        label_scope_override="subject",
        provenance={
            "builder": "bids", "root": str(root), "task": task, "label": f"participants.tsv:{label_column}",
            "classes": list(classes), "segment_s": seg_s, "mne_bids_version": mne_bids.__version__,
            "mne_version": mne.__version__, "n_subjects": len(raws), "source_sha256": hashes,
            "processing": "segment unfiltered raw -> demean -> resample_poly(padtype=line) -> notch; "
                          "epoch-local",
        },
    )
