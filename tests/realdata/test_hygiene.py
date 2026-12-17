"""Split hygiene on real metadata (CLAUDE.md §4) and sanity gate S1 (structural part)."""

import numpy as np

from eeg_nullcheck.core import splits

SEED = 20261216


def test_cross_session_real(bnci_s1, lee_s1):
    for ds, last in ((bnci_s1, "1test"), (lee_s1, "2")):
        folds = splits.honest_split(ds.meta, ds.y, "cross-session", SEED)
        assert len(folds) == 1
        f = folds[0]
        assert set(ds.meta.iloc[f.test]["session"]) == {last}
        assert last not in set(ds.meta.iloc[f.train]["session"])
        assert len(np.intersect1d(f.train, f.test)) == 0


def test_within_session_real_is_run_blocked(bnci_s1):
    sess0 = bnci_s1.meta[bnci_s1.meta["session"] == "0train"]
    folds = splits.honest_split(sess0.reset_index(drop=True), bnci_s1.y[sess0.index], "within-session", SEED)
    assert len(folds) == 6
    for f in folds:
        m = sess0.reset_index(drop=True)
        assert not set(m.iloc[f.train]["run"]) & set(m.iloc[f.test]["run"])


def test_cross_subject_real_and_s1_structural(ds004504_subset):
    ds = ds004504_subset
    honest = splits.honest_split(ds.meta, ds.y, "cross-subject", SEED)
    for f in honest:
        assert not set(ds.meta.iloc[f.train]["subject"]) & set(ds.meta.iloc[f.test]["subject"])
    naive = splits.naive_split(ds.meta, ds.y, "pooled", SEED)
    for f in naive:  # S1: every naive fold shares subjects
        assert set(ds.meta.iloc[f.train]["subject"]) & set(ds.meta.iloc[f.test]["subject"])
