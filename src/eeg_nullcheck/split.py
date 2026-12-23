"""check_split: does a finished split support the claim made from it? (docs/V3_ARCHITECTURE.md §3.3)

Reads window provenance and indices only. No model, no predictions, no threshold.

  S1 error  a test window shares samples with a train or val window of the same recording
  S2 error  a unit the claim holds out is in both train and test
  S3 error  a unit the claim holds out is in both val and test, so model selection saw it
  S4 info   smallest gap between a train and a test window of the same recording, if none overlap
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from eeg_nullcheck.errors import WindowsInvalid
from eeg_nullcheck.findings import Finding, Report
from eeg_nullcheck.windows import Windows

Rows = np.ndarray[Any, np.dtype[np.int64]]
# Session labels repeat across subjects and run labels across sessions, so a unit is the full path to it.
CLAIMS: dict[str, tuple[str, ...]] = {
    "cross-subject": ("subject",),
    "cross-session": ("subject", "session"),
    "cross-run": ("subject", "session", "run"),
    "within-session": (),
}
SHOWN = 5


def check_split(windows: Windows, split: Mapping[str, Any] | Sequence[Mapping[str, Any]], *, claim: str) -> Report:
    """Check one split `{"train": ..., "test": ..., "val": ...}` (val optional), or a list of them, one per fold.

    Indices are row numbers of `windows`, or boolean masks over it.
    """
    if claim not in CLAIMS:
        raise ValueError(f"unknown claim {claim!r}; use one of {list(CLAIMS)}")
    unit = CLAIMS[claim]
    table = windows.table
    absent = [c for c in unit if c not in table]
    if absent:
        raise WindowsInvalid(f"a {claim} claim cannot be checked without the column(s) {absent}")
    single = isinstance(split, Mapping)
    folds: Sequence[Mapping[str, Any]] = [split] if isinstance(split, Mapping) else split
    if len(folds) == 0:
        raise WindowsInvalid("no folds")

    findings: list[Finding] = []
    for k, fold in enumerate(folds):
        findings += _check_fold(windows, _indices(fold, len(windows)), unit, None if single else k)

    not_checked = []
    if "start" not in table:
        not_checked.append("S1 between different rows, and S4: no start and stop columns. Only rows used twice were "
                           "looked for")
    elif {"session", "run"} <= set(table):
        pieces = table.groupby(["subject", "session", "run"])["recording"].nunique()
        if (pieces > 1).any():
            not_checked.append(f"S1 and S4 across recordings: {int((pieces > 1).sum())} run(s) have more than one "
                               f"recording label, e.g. {pieces.idxmax()}. If they are pieces of one recording, give "
                               "them one label")
    if not unit:
        not_checked.append(f"S2 and S3: a {claim} claim holds out no subject, session or run")
    return Report(claim, tuple(findings), tuple(not_checked))


def _check_fold(windows: Windows, idx: dict[str, Rows], unit: tuple[str, ...], fold: int | None) -> list[Finding]:
    table, test = windows.table, idx["test"]
    out = []
    for side in ("train", "val"):
        if side not in idx:
            continue
        rows, gap = _overlaps(windows, idx[side], test)
        if rows:
            out.append(Finding("S1", "error", f"{len(rows)} of {len(test)} test windows share samples with a {side} "
                               f"window. (test row, {side} row): {_some(rows)}", fold, rows=rows))
        elif side == "train" and gap is not None:
            seconds = "" if windows.sfreq is None else f" ({gap / windows.sfreq:g} s)"
            out.append(Finding("S4", "info", "smallest gap between a train and a test window of one recording: "
                               f"{gap} samples{seconds}", fold))
        if unit:
            units = [set(table.iloc[i][list(unit)].itertuples(index=False, name=None)) for i in (idx[side], test)]
            shared = tuple(sorted((u[0] if len(unit) == 1 else u for u in units[0] & units[1]), key=str))
            if shared:
                out.append(Finding("S2" if side == "train" else "S3", "error", f"{len(shared)} of {len(units[1])} test "
                                   f"{unit[-1]}s are also in {side}: {_some(shared)}", fold, units=shared))
    return out


def _overlaps(windows: Windows, other: Rows, test: Rows) -> tuple[tuple[tuple[int, int], ...], int | None]:
    """One (test row, other row) pair for every test row that shares samples with `other`, and the smallest gap
    between rows that do not. Exact, O(n log n)."""
    table = windows.table
    if "start" not in table:
        return tuple((int(i), int(i)) for i in np.intersect1d(test, other)), None
    start, stop = table["start"].to_numpy(), table["stop"].to_numpy()
    codes = table["recording"].factorize()[0]
    order = other[np.lexsort((start[other], codes[other]))]
    tests = test[np.argsort(codes[test], kind="stable")]
    order_codes, test_codes = codes[order], codes[tests]
    pairs: list[tuple[int, int]] = []
    gap: int | None = None
    for rec in np.intersect1d(order_codes, test_codes):
        o = order[slice(*np.searchsorted(order_codes, [rec, rec + 1]))]
        t = tests[slice(*np.searchsorted(test_codes, [rec, rec + 1]))]
        latest = np.maximum.accumulate(stop[o])          # latest stop among the first k rows by start
        k = np.searchsorted(start[o], stop[t], "left")   # rows o[:k] start before the test window ends
        reach = np.where(k > 0, latest[k - 1], start[t])
        hit = (k > 0) & (reach > start[t])
        # first row that attains the running maximum: it starts before the test window ends and stops after it starts
        pairs += zip(t[hit].tolist(), o[np.searchsorted(latest, reach[hit], "left")].tolist(), strict=True)
        before = (start[t] - reach)[~hit & (k > 0)]
        after = (start[o][np.minimum(k, len(o) - 1)] - stop[t])[~hit & (k < len(o))]
        for gaps in (before, after):
            if len(gaps):
                gap = int(gaps.min()) if gap is None else min(gap, int(gaps.min()))
    return tuple(sorted(pairs)), gap


def _indices(fold: Mapping[str, Any], n: int) -> dict[str, Rows]:
    unknown = set(fold) - {"train", "val", "test"}
    missing = {"train", "test"} - set(fold)
    if unknown or missing:
        raise WindowsInvalid(f"a split has the keys train, test and optionally val; missing {sorted(missing)}, "
                             f"unknown {sorted(unknown)}")
    out = {}
    for name, given in fold.items():
        idx = np.asarray(given)
        if idx.dtype == bool:
            if idx.shape != (n,):
                raise WindowsInvalid(f"{name} is a mask of shape {idx.shape}, expected ({n},)")
            idx = np.flatnonzero(idx)
        if idx.size == 0:
            raise WindowsInvalid(f"{name} is empty")
        if idx.dtype.kind not in "iu" or idx.ndim != 1:
            raise WindowsInvalid(f"{name} must be a list of integer row numbers or a boolean mask")
        if idx.min() < 0 or idx.max() >= n:
            raise WindowsInvalid(f"{name} has row numbers outside 0..{n - 1}")
        if len(np.unique(idx)) != len(idx):
            raise WindowsInvalid(f"{name} repeats row numbers")
        out[name] = idx.astype(np.int64)
    return out


def _some(items: Sequence[Any]) -> str:
    more = f" and {len(items) - SHOWN} more" if len(items) > SHOWN else ""
    return ", ".join(str(i) for i in items[:SHOWN]) + more
