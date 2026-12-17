"""NullCheck on your own NumPy epochs (SPEC §2.1), shown on real BNCI2014_001 subject 1.

Download the data first (python scripts/download.py --datasets BNCI2014_001 --subjects 1). This example never
downloads: a missing file raises MissingDataError.

    python examples/from_arrays.py --out reports/examples/from_arrays
    python examples/from_arrays.py --probes P1 P4 --out /tmp/nc     # quick: no estimator fits

Each array is cut by sample index from the unfiltered recording: X is the task window (cue + 0.5-2.5 s),
X_pre the P5 window (cue - 1.5 to -0.2 s), aux the EOG channels over the task window. trial_index is the
trial's position within its run, which lets P4 test trial order.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mne
import numpy as np
from moabb.datasets import BNCI2014_001

from eeg_nullcheck import audit, from_arrays, render_html
from eeg_nullcheck.builders._common import call_offline  # blocks the network: never downloads

CLASSES = ("left_hand", "right_hand")


def bnci_arrays(subject: int) -> dict[str, object]:
    """Task windows, P5 windows, EOG, labels and run structure for one BNCI2014_001 subject."""
    dataset = BNCI2014_001()
    sessions = call_offline(lambda: dataset.get_data([subject]), f"BNCI2014_001 subject {subject}")[subject]
    event_id = {c: int(dataset.event_id[c]) for c in CLASSES}
    name_of = {v: k for k, v in event_id.items()}
    X, X_pre, eog, y, sess, runs, trial = [], [], [], [], [], [], []
    ch_names: list[str] = []
    for session in sorted(sessions):
        for run in sorted(sessions[session]):
            raw = sessions[session][run]
            sf = raw.info["sfreq"]
            events = mne.find_events(raw, shortest_event=0, verbose=False)  # BNCI raws carry a stim channel
            events = events[np.isin(events[:, 2], list(event_id.values()))]
            cue = events[:, 0] - raw.first_samp + round(float(dataset.interval[0]) * sf)
            eeg = raw.get_data(picks="eeg")
            ch_names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]
            ocular = raw.get_data(picks="eog")
            task0, task_len = round(0.5 * sf), round(2.0 * sf)
            pre0, pre_len = round(-1.5 * sf), round(1.3 * sf)
            X += [eeg[:, c + task0:c + task0 + task_len] for c in cue]
            X_pre += [eeg[:, c + pre0:c + pre0 + pre_len] for c in cue]
            eog += [ocular[:, c + task0:c + task0 + task_len] for c in cue]
            y += [name_of[int(code)] for code in events[:, 2]]
            sess += [session] * len(cue)
            runs += [run] * len(cue)
            trial += list(range(len(cue)))
    return {"X": np.stack(X), "y": np.array(y), "sfreq": sf, "ch_names": ch_names,
            "subject": np.full(len(y), subject), "session": np.array(sess), "run": np.array(runs),
            "trial_index": np.array(trial), "aux": {"eog": np.stack(eog)}, "X_pre": np.stack(X_pre)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--probes", nargs="+", default=None, help="subset of P1-P6 (default: all)")
    ap.add_argument("--out", type=Path, default=Path("reports/examples/from_arrays"))
    a = ap.parse_args()

    ds = from_arrays(**bnci_arrays(a.subject), line_freq=50.0)  # BNCI2014_001: 50 Hz mains (verified Day 1)
    result = audit(ds, probes=a.probes or "all")
    result.to_json(a.out / "nullcheck-report.json")
    render_html(result, a.out / "nullcheck-report.html")
    print(f"{result.summary_state}: wrote {a.out / 'nullcheck-report.html'}")


if __name__ == "__main__":
    main()
