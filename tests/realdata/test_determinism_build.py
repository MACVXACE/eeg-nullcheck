"""Building the same real dataset twice gives bit-identical arrays (CLAUDE.md §5)."""

import numpy as np

from eeg_nullcheck.builders import build_moabb


def test_bnci_build_bit_identical(bnci_s1, manifest_path):
    again = build_moabb("BNCI2014_001", [1], manifest=manifest_path)
    assert np.array_equal(bnci_s1.eeg, again.eeg)
    assert np.array_equal(bnci_s1.aux["eog"], again.aux["eog"])
    assert np.array_equal(bnci_s1.eeg_pre, again.eeg_pre, equal_nan=True)
    assert bnci_s1.meta.equals(again.meta)
