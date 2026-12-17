"""Seeded RNG, permutation schemes, p-values and subject-level bootstrap (SPEC §3.4). LOCKED at Gate 1."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray


def _key_ints(keys: Sequence[object]) -> list[int]:
    return [int.from_bytes(hashlib.sha256(repr(k).encode()).digest()[:4], "little") for k in keys]


def make_rng(seed: int, *keys: object) -> np.random.Generator:
    """Independent stream keyed by (seed, *keys); identical inputs give identical streams."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, *_key_ints(keys)])))


def derive_int_seed(seed: int, *keys: object) -> int:
    """Integer random_state for scikit-learn objects, derived like make_rng."""
    ss = np.random.SeedSequence([seed, *_key_ints(keys)])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def permute_labels_by_subject(y: NDArray[Any], subject: NDArray[Any], rng: np.random.Generator) -> NDArray[Any]:
    """Subject-level null (label_scope='subject'): permute the subject->label map across subjects;
    every segment inherits its subject's new label."""
    subjects = np.unique(subject)
    labels = np.array([y[subject == s][0] for s in subjects])
    new = labels[rng.permutation(len(labels))]
    mapping = dict(zip(subjects.tolist(), new.tolist(), strict=True))
    return np.asarray([mapping[s] for s in subject.tolist()])


def permute_labels_within_run(y: NDArray[Any], run_key: NDArray[Any], rng: np.random.Generator) -> NDArray[Any]:
    """Trial-level null (label_scope='trial'): shuffle labels within each run (keeps per-run counts)."""
    out = np.array(y, copy=True)
    for r in np.unique(run_key):
        idx = np.flatnonzero(run_key == r)
        out[idx] = y[idx[rng.permutation(len(idx))]]
    return out


def p_value(null: NDArray[np.float64], observed: float) -> float:
    """(1 + #{null >= observed}) / (n_perm + 1)."""
    return float((1 + np.sum(np.asarray(null) >= observed)) / (len(null) + 1))


def subject_bootstrap(stat: Callable[[NDArray[Any]], float], subjects: NDArray[Any],
                      rng: np.random.Generator, b: int, ci: tuple[float, float] = (2.5, 97.5)
                      ) -> tuple[float, float, NDArray[np.float64]]:
    """Resample unique subjects with replacement B times; stat receives the resampled subject array
    (duplicates allowed). Returns (lo, hi, distribution)."""
    uniq = np.unique(subjects)
    dist = np.empty(b, dtype=np.float64)
    for i in range(b):
        dist[i] = stat(uniq[rng.integers(0, len(uniq), len(uniq))])
    lo, hi = np.percentile(dist, ci)
    return float(lo), float(hi), dist


def expand_subject_indices(chosen: NDArray[Any], subject: NDArray[Any]) -> NDArray[np.int64]:
    """Epoch indices for a resampled subject list (each occurrence contributes all its epochs)."""
    parts = [np.flatnonzero(subject == s) for s in chosen.tolist()]
    return np.concatenate(parts).astype(np.int64) if parts else np.zeros(0, dtype=np.int64)


def lag1_agreement(y: NDArray[Any], run_key: NDArray[Any], order_key: NDArray[Any]) -> float:
    """Fraction of consecutive within-run trial pairs sharing a label (P4 sequence statistic)."""
    same, total = 0, 0
    for r in np.unique(run_key):
        idx = np.flatnonzero(run_key == r)
        seq = y[idx[np.argsort(order_key[idx], kind="stable")]]
        same += int(np.sum(seq[1:] == seq[:-1]))
        total += max(0, len(seq) - 1)
    return float(same / total) if total else float("nan")
