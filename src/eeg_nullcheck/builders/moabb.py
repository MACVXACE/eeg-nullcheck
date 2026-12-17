"""MOABB builder (SPEC §2.3). v1.0 accepts only the two Day-1-verified datasets.

Raws come from dataset.get_data(): the moabb 1.7.2 paradigm keeps EEG channels only by default,
which would drop P6's EOG/EMG inputs (NC-07). Nothing is filtered on continuous data.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import mne
import moabb
import numpy as np
import pandas as pd
from moabb.datasets import BNCI2014_001, Lee2019_MI

from eeg_nullcheck.builders._common import call_offline, mne_data_root, slice_and_prepare, verify_files
from eeg_nullcheck.config import locked
from eeg_nullcheck.container import AuditDataset
from eeg_nullcheck.dsp import resample_factors
from eeg_nullcheck.errors import ContainerInvalid, DatasetNotVerified, LineFreqUnknown, MissingDataError


@dataclass(frozen=True)
class VerifiedDataset:
    make: Callable[[], Any]
    constructor: str
    line_freq: float        # verified Day 1 (docs/RUNLOG.md, day1_cues.txt)
    aux_kinds: tuple[str, ...]


VERIFIED: dict[str, VerifiedDataset] = {
    "BNCI2014_001": VerifiedDataset(lambda: BNCI2014_001(), "BNCI2014_001()", 50.0, ("eog",)),
    "Lee2019_MI": VerifiedDataset(lambda: Lee2019_MI(train_run=True, test_run=True),
                                  "Lee2019_MI(train_run=True, test_run=True)", 60.0, ("emg",)),
}


def _events(raw: mne.io.BaseRaw, codes: list[int]) -> np.ndarray[Any, np.dtype[np.int64]]:
    if len(mne.pick_types(raw.info, stim=True)):
        ev = mne.find_events(raw, shortest_event=0, verbose=False)
    else:
        ev, _ = mne.events_from_annotations(raw, verbose=False)
    ev = np.asarray(ev, dtype=np.int64)
    return ev[np.isin(ev[:, 2], codes)]


def build_moabb(name: str, subjects: Sequence[int], classes: Sequence[str] = ("left_hand", "right_hand"),
                manifest: Path | None = Path("data/MANIFEST.sha256"),
                with_pre: bool = True) -> AuditDataset:
    """Build an AuditDataset from a verified MOABB dataset.

    manifest: path to data/MANIFEST.sha256; every source file is size- and hash-checked against it.
    Passing None skips the hash check and is recorded in provenance (allowed only in Python API use).
    """
    if name not in VERIFIED:
        raise DatasetNotVerified(f"{name!r} is not in the v1.0 verified list: {sorted(VERIFIED)}")
    spec = VERIFIED[name]
    cfg = locked()["signal"]
    ds = spec.make()
    unknown = [c for c in classes if c not in ds.event_id]
    if unknown:
        raise ContainerInvalid(f"classes {unknown} not in {name} event_id {ds.event_id}")
    codes = [int(ds.event_id[c]) for c in classes]
    code_to_class = {int(ds.event_id[c]): c for c in classes}
    interval0, interval1 = float(ds.interval[0]), float(ds.interval[1])
    tw0, tw1 = (float(v) for v in cfg["task_window_s"])
    pw0, pw1 = (float(v) for v in cfg["pre_window_s"])
    guard = float(cfg["guard_s"])

    eeg_list: list[np.ndarray[Any, Any]] = []
    pre_list: list[np.ndarray[Any, Any]] = []
    valid_list: list[np.ndarray[Any, Any]] = []
    y_list: list[str] = []
    meta_rows: list[dict[str, Any]] = []
    aux_lists: dict[str, list[np.ndarray[Any, Any]]] = {k: [] for k in spec.aux_kinds}
    aux_names: dict[str, list[str]] = {}
    ch_names: list[str] | None = None
    hashes: dict[str, str] = {}

    for s in subjects:
        paths = [Path(p) for p in call_offline(partial(ds.data_path, s), f"{name} subject {s}")]
        if manifest is not None:
            hashes.update(verify_files(paths, manifest, mne_data_root()))
        else:
            missing = [str(p) for p in paths if not p.exists()]
            if missing:
                raise MissingDataError(f"missing files for {name} subject {s}: {missing}")
        tree = call_offline(partial(ds.get_data, [s]), f"{name} subject {s}")[s]
        for sess in sorted(tree):
            for run in sorted(tree[sess]):
                raw = tree[sess][run]
                sf = float(raw.info["sfreq"])
                info_line = raw.info["line_freq"]
                if info_line is not None and float(info_line) != spec.line_freq:
                    raise LineFreqUnknown(f"{name} s{s} {sess}/{run}: info line_freq {info_line} != "
                                          f"verified {spec.line_freq}")
                eeg_picks = mne.pick_types(raw.info, eeg=True)
                names = [raw.ch_names[i] for i in eeg_picks]
                if ch_names is None:
                    ch_names = names
                elif names != ch_names:
                    raise ContainerInvalid(f"{name} s{s} {sess}/{run}: EEG channel list differs")
                ev = _events(raw, codes)
                if len(ev) == 0:
                    raise MissingDataError(f"{name} s{s} {sess}/{run}: no events for {list(classes)}")
                cue = ev[:, 0] - raw.first_samp + round(interval0 * sf)
                task_start = cue + round(tw0 * sf)
                task_len = round((tw1 - tw0) * sf)
                eeg_data = raw.get_data(picks=eeg_picks)
                eeg_list.append(slice_and_prepare(eeg_data, task_start, task_len, sf, spec.line_freq))
                for kind in spec.aux_kinds:
                    picks = mne.pick_types(raw.info, eog=kind == "eog", emg=kind == "emg", eeg=False)
                    if len(picks) == 0:
                        raise MissingDataError(f"{name} s{s} {sess}/{run}: expected {kind} channels")
                    aux_names.setdefault(kind, [raw.ch_names[i] for i in picks])
                    aux_lists[kind].append(slice_and_prepare(raw.get_data(picks=picks), task_start,
                                                             task_len, sf, spec.line_freq))
                if with_pre:
                    pre_start = cue + round(pw0 * sf)
                    pre_len = round((pw1 - pw0) * sf)
                    imagery_len = round((interval1 - interval0) * sf)
                    prev_end = np.concatenate([[-1], (cue + imagery_len)[:-1]])
                    valid = (pre_start >= 0) & (pre_start > prev_end) \
                        & (pre_start + pre_len <= cue - round(guard * sf))
                    up, down = resample_factors(sf)
                    pre = np.full((len(cue), len(eeg_picks), -(-pre_len * up // down)), np.nan)
                    if valid.any():  # invalid windows stay NaN: any accidental read fails loudly
                        pre[valid] = slice_and_prepare(eeg_data, pre_start[valid], pre_len, sf,
                                                       spec.line_freq)
                    pre_list.append(pre)
                    valid_list.append(valid)
                y_list.extend(code_to_class[int(c)] for c in ev[:, 2])
                for i, c in enumerate(cue):
                    meta_rows.append({
                        "subject": int(s), "session": str(sess), "run": str(run),
                        "trial_index_in_run": i, "cue_sample": int(c),
                        "pre_start_sample": int(cue[i] + round(pw0 * sf)),
                        "pre_stop_sample": int(cue[i] + round(pw0 * sf) + round((pw1 - pw0) * sf)),
                        "guard_samples": round(guard * sf), "sfreq_native": sf,
                        "source": f"moabb:{name}",
                    })

    if ch_names is None:
        raise MissingDataError(f"no data loaded for {name} subjects {list(subjects)}")
    return AuditDataset(
        eeg=np.concatenate(eeg_list),
        y=np.asarray(y_list),
        meta=pd.DataFrame(meta_rows),
        ch_names=ch_names,
        line_freq=spec.line_freq,
        aux={k: np.concatenate(v) for k, v in aux_lists.items()},
        aux_ch_names=aux_names,
        eeg_pre=np.concatenate(pre_list) if with_pre else None,
        pre_valid=np.concatenate(valid_list) if with_pre else None,
        provenance={
            "builder": "moabb", "dataset": name, "constructor": spec.constructor,
            "moabb_version": moabb.__version__, "mne_version": mne.__version__,
            "subjects": [int(s) for s in subjects], "classes": list(classes),
            "manifest": str(manifest) if manifest is not None else "NOT VERIFIED (manifest=None)",
            "source_sha256": hashes,
            "processing": "slice unfiltered raw -> demean -> resample_poly(padtype=line) -> notch; epoch-local",
        },
    )
