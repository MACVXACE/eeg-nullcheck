"""Data-free properties of the v2 harness (docs/V2_FM_PLAN.md §4): cache-key sensitivity, oracle fingerprint
and progress throttling. The bit-identical regression against locked audit() needs real data and lives in
tests/realdata/test_v2_harness_real.py. Fold index arrays here are small index arrays (CLAUDE.md §1 allows them in
tests/unit for combinatorial properties of splits); no signal is built.
"""

import hashlib
import io
import json
from pathlib import Path

import numpy as np

from eeg_nullcheck.core.splits import Fold
from eeg_nullcheck.fm import harness as h

REPO = Path(__file__).resolve().parents[2]


def _folds(test_last=(4, 5)):
    return [Fold(np.array([2, 3, 4, 5]), np.array([0, 1]), "1", "user/1/0"),
            Fold(np.array([0, 1, 2, 3]), np.array(test_last), "1", "user/1/1")]


def test_locked_files_are_exactly_the_hash_locked_oracle():
    lock = {}
    for line in (REPO / "eval" / "LOCK.sha256").read_text().splitlines():
        if line and not line.startswith("#"):
            digest, rel = line.split("  ", 1)
            lock[rel] = digest
    mine = {"src/eeg_nullcheck/" + p.relative_to(h.PKG).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in h.locked_files()}
    assert mine == lock
    assert len(h.oracle_sha256()) == 64


def test_split_hash_is_sensitive_to_every_fold_property():
    base = h.split_hash(_folds(), "per-subject")
    assert base == h.split_hash(_folds(), "per-subject")
    assert base != h.split_hash(_folds(test_last=(5, 4)), "per-subject")     # order
    assert base != h.split_hash(_folds(), "pooled")                           # fit scope
    renamed = _folds()
    renamed[1] = Fold(renamed[1].train, renamed[1].test, "1", "user/1/9")
    assert base != h.split_hash(renamed, "per-subject")                       # name
    assert base != h.split_hash(_folds()[:1], "per-subject")                  # fold count


def test_cache_key_covers_every_field():
    args = dict(dataset="d" * 64, split="s" * 64, seed=20261216, n_perm=200, family="eog",
                oracle="o" * 64, versions={"numpy": "2.5.5"})
    key, pre = h.cache_key(**args)
    assert (key, pre) == h.cache_key(**args)
    assert hashlib.sha256(pre.encode()).hexdigest() == key
    assert set(json.loads(pre)) == {"schema", "dataset_sha256", "split_hash", "seed", "n_perm", "family",
                                    "oracle", "versions"}
    changes = dict(dataset="e" * 64, split="t" * 64, seed=1, n_perm=199, family="eeg_high", oracle="p" * 64,
                   versions={"numpy": "2.5.6"})
    for field, value in changes.items():
        assert h.cache_key(**{**args, field: value})[0] != key, field


def test_default_key_uses_live_oracle_and_versions():
    _, pre = h.cache_key("d" * 64, "s" * 64, 1, 2, "eog")
    doc = json.loads(pre)
    assert doc["oracle"] == h.oracle_sha256()
    assert doc["versions"] == h.numeric_versions()
    assert set(doc["versions"]) == {"eeg_nullcheck", "numpy", "scipy", "scikit-learn"}


def test_progress_throttles_but_always_prints_the_last_tick():
    buf = io.StringIO()
    p = h.Progress(buf, every_s=1e9)
    p.start("P6/eog", 5)
    for i in range(1, 6):
        p.tick("P6/eog", i, 5)
    lines = buf.getvalue().splitlines()
    assert len(lines) == 2 and lines[1].split("] ", 1)[1].startswith("P6/eog perm 5/5")
    assert "ETA 0h00m00s" in lines[1]


def test_progress_unthrottled_prints_every_tick():
    buf = io.StringIO()
    p = h.Progress(buf, every_s=0.0)
    p.start("P5", 3)
    for i in range(1, 4):
        p.tick("P5", i, 3)
    assert len(buf.getvalue().splitlines()) == 4
