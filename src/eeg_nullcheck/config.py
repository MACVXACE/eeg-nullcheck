"""Loader for the hash-locked oracle configuration (src/eeg_nullcheck/core/locked.yaml).

The file ships inside the package so pip-installed users run the exact locked oracle.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from eeg_nullcheck.errors import ContainerInvalid

LOCKED_CONFIG = Path(__file__).resolve().parent / "core" / "locked.yaml"


@lru_cache(maxsize=1)
def locked() -> dict[str, Any]:
    """Return the locked configuration as a nested dict (read once per process)."""
    if not LOCKED_CONFIG.exists():
        raise ContainerInvalid(f"locked config not found at {LOCKED_CONFIG}")
    with LOCKED_CONFIG.open() as f:
        cfg: dict[str, Any] = yaml.safe_load(f)
    pre_end = float(cfg["signal"]["pre_window_s"][1])
    if pre_end > -float(cfg["signal"]["guard_s"]):
        raise ContainerInvalid("pre_window_s end must be <= -guard_s (SPEC §3.3)")
    return cfg
