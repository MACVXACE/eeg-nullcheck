"""Dataset builders. CLI scope: MOABB (two verified datasets) and mne-bids-readable BIDS."""

from eeg_nullcheck.builders.bids import build_bids
from eeg_nullcheck.builders.moabb import VERIFIED, build_moabb

__all__ = ["VERIFIED", "build_bids", "build_moabb"]
