"""Dataset builders. CLI scope: MOABB (two verified datasets) and mne-bids-readable BIDS.
Python API also: from_epochs (mne.Epochs) and from_arrays (NumPy), NC-38."""

from eeg_nullcheck.builders.arrays import from_arrays
from eeg_nullcheck.builders.bids import build_bids
from eeg_nullcheck.builders.epochs import from_epochs
from eeg_nullcheck.builders.moabb import VERIFIED, build_moabb

__all__ = ["VERIFIED", "build_bids", "build_moabb", "from_arrays", "from_epochs"]
