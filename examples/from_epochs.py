"""NullCheck on your own mne.Epochs (SPEC §2.1), shown on real BNCI2014_001 subject 1.

Download the data first (python scripts/download.py --datasets BNCI2014_001 --subjects 1). This example never
downloads: a missing file raises MissingDataError.

    python examples/from_epochs.py --out reports/examples/from_epochs
    python examples/from_epochs.py --probes P1 P4 --out /tmp/nc     # quick: no estimator fits

The epochs are cut so that time 0 is the cue, with no baseline correction and no filtering. NullCheck slices
the task window (cue + 0.5-2.5 s) and the P5 window (cue - 1.5 to -0.2 s) from each epoch itself.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from moabb.datasets import BNCI2014_001

from eeg_nullcheck import audit, from_epochs, render_html
from eeg_nullcheck.builders._common import call_offline  # blocks the network: never downloads

CLASSES = ("left_hand", "right_hand")


def bnci_epochs(subject: int) -> mne.Epochs:
    """Cue-locked epochs from the unfiltered MOABB recordings of one BNCI2014_001 subject."""
    dataset = BNCI2014_001()
    sessions = call_offline(lambda: dataset.get_data([subject]), f"BNCI2014_001 subject {subject}")[subject]
    event_id = {c: int(dataset.event_id[c]) for c in CLASSES}
    parts = []
    for session in sorted(sessions):
        for run in sorted(sessions[session]):
            raw = sessions[session][run]
            events = mne.find_events(raw, shortest_event=0, verbose=False)  # BNCI raws carry a stim channel
            events = events[np.isin(events[:, 2], list(event_id.values()))]
            events[:, 0] += round(float(dataset.interval[0]) * raw.info["sfreq"])  # trial start -> cue
            metadata = pd.DataFrame({"subject": [subject] * len(events), "session": session, "run": run})
            parts.append(mne.Epochs(raw, events, event_id=event_id, tmin=-1.5, tmax=2.5, baseline=None,
                                    preload=True, metadata=metadata, verbose=False))
    return mne.concatenate_epochs(parts, verbose=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--probes", nargs="+", default=None, help="subset of P1-P6 (default: all)")
    ap.add_argument("--out", type=Path, default=Path("reports/examples/from_epochs"))
    a = ap.parse_args()

    epochs = bnci_epochs(a.subject)
    ds = from_epochs(epochs, labels="event", subject="subject", session="session", run="run",
                     task_window=(0.5, 2.5), line_freq=50.0)  # BNCI2014_001: 50 Hz mains (verified Day 1)
    result = audit(ds, probes=a.probes or "all")
    result.to_json(a.out / "nullcheck-report.json")
    render_html(result, a.out / "nullcheck-report.html")
    print(f"{result.summary_state}: wrote {a.out / 'nullcheck-report.html'}")


if __name__ == "__main__":
    main()
