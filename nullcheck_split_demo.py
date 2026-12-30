"""NullCheck split demo for Demo Day: the same 10 people, split two ways.

Usage: python nullcheck_split_demo.py shuffled   (split by window: leaks people, exits 1)
       python nullcheck_split_demo.py by-person  (split by person: clean, exits 0)
"""
import sys

import numpy as np

import eeg_nullcheck as nc

mode = sys.argv[1] if len(sys.argv) > 1 else "shuffled"

# 10 people, 40 two-second windows each, one recording per person. No EEG: only where each window came from.
subject = np.repeat(np.arange(10), 40)
start = np.tile(np.arange(40) * 500, 10)
y = np.tile([0, 1, 1, 0], 100)
w = nc.Windows.from_columns(y=y, subject=subject, recording=subject, start=start, stop=start + 500, sfreq=250)

if mode == "shuffled":  # the common shortcut: shuffle windows, so every person lands in train and test
    order = np.random.default_rng(0).permutation(len(y))
    train, test = order[:320], order[320:]
else:  # what a cross-subject claim needs: whole people held out
    train, test = np.flatnonzero(subject < 8), np.flatnonzero(subject >= 8)

report = nc.check_split(w, {"train": train, "test": test}, claim="cross-subject")
print(report)
sys.exit(1 if report.errors else 0)
