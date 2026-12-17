"""Naive and honest splits (SPEC §3.1-3.2). LOCKED at Gate 1.

A Split is a list of Fold objects with global epoch indices. For per-subject fit scope each fold
belongs to exactly one subject (`unit`); for pooled scope `unit` is "pooled".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold

from eeg_nullcheck.config import locked
from eeg_nullcheck.core.stats import derive_int_seed
from eeg_nullcheck.errors import ContainerInvalid

Claim = Literal["cross-subject", "cross-session", "within-session"]
FitScope = Literal["pooled", "per-subject"]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class Fold:
    train: IntArray
    test: IntArray
    unit: str  # subject id for per-subject folds, "pooled" otherwise
    name: str


def infer_claim(meta: pd.DataFrame, label_scope: str) -> Claim:
    """SPEC §3.1 auto rule."""
    if label_scope == "subject":
        return "cross-subject"
    if bool((meta.groupby("subject")["session"].nunique() >= 2).all()):
        return "cross-session"
    return "within-session"


def infer_fit_scope(label_scope: str) -> FitScope:
    return "pooled" if label_scope == "subject" else "per-subject"


def _chronological_order(meta: pd.DataFrame, idx: IntArray) -> IntArray:
    """Order indices by (session, run, trial_index_in_run); session/run labels sort lexically in
    recording order for the verified datasets (BNCI '0train'<'1test', runs '0'..'5'; Lee '1'<'2',
    '1train'<'4test'). Verified in docs/RUNLOG.md (Day 1)."""
    sub = meta.iloc[idx]
    order = np.lexsort((sub["trial_index_in_run"].to_numpy(), sub["run"].astype(str).to_numpy(),
                        sub["session"].astype(str).to_numpy()))
    return idx[order]


def naive_split(meta: pd.DataFrame, y: NDArray[Any], fit_scope: FitScope, seed: int) -> list[Fold]:
    """'Naive shuffled 5-fold (common practice)': StratifiedKFold over the fit-scope units."""
    k = int(locked()["splits"]["naive_n_splits"])
    folds: list[Fold] = []
    units = ["pooled"] if fit_scope == "pooled" else sorted(meta["subject"].unique().tolist(), key=str)
    for unit in units:
        idx = np.arange(len(meta), dtype=np.int64) if unit == "pooled" else \
            np.flatnonzero(meta["subject"].to_numpy() == unit).astype(np.int64)
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=derive_int_seed(seed, "naive", unit))
        for f, (tr, te) in enumerate(skf.split(np.zeros(len(idx)), y[idx])):
            folds.append(Fold(idx[tr], idx[te], str(unit), f"naive/{unit}/{f}"))
    return folds


def contiguous_guarded_folds(order: IntArray, n_blocks: int, guard: int) -> list[tuple[IntArray, IntArray]]:
    """5 contiguous chronological blocks; drop `guard` trials on each side of every internal boundary
    from all folds (train and test). Returns (train, test) pairs of global indices."""
    n = len(order)
    if n < n_blocks * (2 * guard + 2):
        raise ContainerInvalid(f"{n} trials too few for {n_blocks} guarded blocks")
    edges = np.linspace(0, n, n_blocks + 1).round().astype(np.int64)
    dropped = np.zeros(n, dtype=bool)
    for b in edges[1:-1]:
        dropped[max(0, b - guard):min(n, b + guard)] = True
    block = np.searchsorted(edges[1:], np.arange(n), side="right")
    pairs = []
    for b in range(n_blocks):
        te = order[(block == b) & ~dropped]
        tr = order[(block != b) & ~dropped]
        pairs.append((tr, te))
    return pairs


def honest_split(meta: pd.DataFrame, y: NDArray[Any], claim: Claim, seed: int) -> list[Fold]:
    """SPEC §3.2 honest split for the claim."""
    cfg = locked()["splits"]
    folds: list[Fold] = []
    if claim == "cross-subject":
        k = int(cfg["honest_group_n_splits"])
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=derive_int_seed(seed, "honest"))
        groups = meta["subject"].astype(str).to_numpy()
        for f, (tr, te) in enumerate(sgkf.split(np.zeros(len(meta)), y, groups)):
            folds.append(Fold(tr.astype(np.int64), te.astype(np.int64), "pooled", f"honest/cross-subject/{f}"))
        return folds
    for subj in sorted(meta["subject"].unique().tolist(), key=str):
        idx = np.flatnonzero(meta["subject"].to_numpy() == subj).astype(np.int64)
        sessions = sorted(meta.iloc[idx]["session"].astype(str).unique().tolist())
        if claim == "cross-session":
            if len(sessions) < 2:
                raise ContainerInvalid(f"subject {subj}: cross-session claim needs >= 2 sessions")
            last = sessions[-1]
            is_last = meta.iloc[idx]["session"].astype(str).to_numpy() == last
            folds.append(Fold(idx[~is_last], idx[is_last], str(subj), f"honest/cross-session/{subj}"))
            continue
        for sess in sessions:
            sidx = idx[meta.iloc[idx]["session"].astype(str).to_numpy() == sess]
            runs = meta.iloc[sidx]["run"].astype(str).to_numpy()
            if len(np.unique(runs)) >= 2:
                for f, (tr, te) in enumerate(LeaveOneGroupOut().split(sidx, groups=runs)):
                    folds.append(Fold(sidx[tr], sidx[te], str(subj), f"honest/within-run/{subj}/{sess}/{f}"))
            else:
                order = _chronological_order(meta, sidx)
                pairs = contiguous_guarded_folds(order, int(cfg["contiguous_blocks"]),
                                                 int(cfg["contiguous_guard_trials"]))
                for f, (tr, te) in enumerate(pairs):
                    folds.append(Fold(tr, te, str(subj), f"honest/within-blocks/{subj}/{sess}/{f}"))
    return folds


def same_membership(a: list[Fold], b: list[Fold]) -> bool:
    """True if two splits put every epoch in the same test fold partition (P2 'already honest')."""
    def key(folds: list[Fold]) -> set[frozenset[int]]:
        return {frozenset(f.test.tolist()) for f in folds}
    return key(a) == key(b)
