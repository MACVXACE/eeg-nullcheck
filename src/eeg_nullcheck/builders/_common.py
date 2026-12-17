"""Shared builder utilities: manifest verification and epoch slicing."""

from __future__ import annotations

import hashlib
import os
import socket
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mne
import numpy as np
from numpy.typing import NDArray

from eeg_nullcheck.dsp import prepare_epoch
from eeg_nullcheck.errors import MissingDataError


class _NetworkAttempt(Exception):
    """Raised inside offline() when library code tries to open a network connection."""


@contextmanager
def offline() -> Iterator[None]:
    """Block outbound connections. Builders never download: only scripts/download.py touches the
    network (CLAUDE.md §9). MOABB's data_path() downloads silently when files are missing; inside
    this context that attempt raises instead."""
    real_connect = socket.socket.connect
    real_create = socket.create_connection

    def refuse(*_a: Any, **_k: Any) -> Any:
        raise _NetworkAttempt("network access attempted")

    socket.socket.connect = refuse  # type: ignore[method-assign]
    socket.create_connection = refuse
    try:
        yield
    finally:
        socket.socket.connect = real_connect  # type: ignore[method-assign]
        socket.create_connection = real_create


def call_offline[T](fn: Callable[[], T], what: str) -> T:
    """Run fn with the network blocked; a download attempt becomes MissingDataError."""
    try:
        with offline():
            return fn()
    except Exception as exc:
        chain: BaseException | None = exc
        while chain is not None:
            if isinstance(chain, _NetworkAttempt) or "network access attempted" in str(chain):
                raise MissingDataError(f"{what} is not downloaded (a download was attempted and "
                                       f"blocked); run scripts/download.py") from exc
            chain = chain.__cause__ or chain.__context__
        raise


def mne_data_root() -> Path:
    """The MNE data directory MOABB downloads into (MNE_DATA config, else ~/mne_data)."""
    configured = mne.get_config("MNE_DATA")
    return Path(configured).expanduser() if configured else Path.home() / "mne_data"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(manifest: Path) -> dict[str, tuple[str, int]]:
    """Parse data/MANIFEST.sha256 lines: '<sha256>  <bytes>  <relative path>'."""
    if not manifest.exists():
        raise MissingDataError(f"data manifest not found: {manifest} (run scripts/download.py)")
    out: dict[str, tuple[str, int]] = {}
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        digest, size, rel = line.split("  ", 2)
        out[rel] = (digest, int(size))
    return out


def verify_files(paths: list[Path], manifest: Path, root: Path | None = None) -> dict[str, str]:
    """Check every file exists and matches the manifest (size, then SHA-256). Returns {rel: sha256}."""
    entries = load_manifest(manifest)
    root_ = root or mne_data_root()
    verified: dict[str, str] = {}
    for p in paths:
        if not p.exists():
            raise MissingDataError(f"data file missing: {p}")
        rel = os.path.relpath(p, root_)
        if rel not in entries:
            raise MissingDataError(f"{rel} is not in {manifest}; re-run scripts/download.py for it")
        digest, size = entries[rel]
        if p.stat().st_size != size or sha256_file(p) != digest:
            raise MissingDataError(f"{rel} does not match its manifest entry (size or SHA-256)")
        verified[rel] = digest
    return verified


def slice_and_prepare(data: NDArray[np.float64], starts: NDArray[np.int64], length: int,
                      sfreq: float, line_freq: float) -> NDArray[np.float64]:
    """Slice [start, start+length) from unfiltered continuous data and run prepare_epoch per epoch.

    data: (n_channels, n_samples) volts. Returns (n_epochs, n_channels, n_times_250).
    Raises MissingDataError if any window falls outside the recording (no padding, no fallback).
    """
    if np.any(starts < 0) or np.any(starts + length > data.shape[1]):
        raise MissingDataError("an epoch window falls outside the recording")
    return np.stack([prepare_epoch(data[:, s:s + length], sfreq, line_freq) for s in starts])
