"""Split invariants on constructed index metadata (combinatorial properties; CLAUDE.md §1).
The same invariants are re-checked on real dataset metadata in tests/realdata/test_hygiene.py."""

import itertools

import numpy as np
import pandas as pd

from eeg_nullcheck.core import splits

SEED = 20261216


def meta_trials(n_subj=3, sessions=("0train", "1test"), runs=("0", "1"), per_run=20):
    rows = []
    for s, ses, r in itertools.product(range(n_subj), sessions, runs):
        for i in range(per_run):
            rows.append({"subject": s, "session": ses, "run": r, "trial_index_in_run": i})
    m = pd.DataFrame(rows)
    y = np.where(m["trial_index_in_run"] % 2 == 0, "L", "R")
    return m, y


def meta_subjects(n_per_class=6, segs=10):
    rows, y = [], []
    for s in range(2 * n_per_class):
        for i in range(segs):
            rows.append({"subject": f"sub{s}", "session": "1", "run": "1", "trial_index_in_run": i})
            y.append("A" if s < n_per_class else "C")
    return pd.DataFrame(rows), np.array(y)


def test_cross_subject_honest_has_no_shared_subject_and_covers_all():
    m, y = meta_subjects()
    folds = splits.honest_split(m, y, "cross-subject", SEED)
    seen = np.concatenate([f.test for f in folds])
    assert sorted(seen.tolist()) == list(range(len(m)))
    for f in folds:
        assert not set(m.iloc[f.train]["subject"]) & set(m.iloc[f.test]["subject"])


def test_naive_pooled_split_shares_subjects():
    m, y = meta_subjects()
    folds = splits.naive_split(m, y, "pooled", SEED)
    assert all(set(m.iloc[f.train]["subject"]) & set(m.iloc[f.test]["subject"]) for f in folds)


def test_cross_session_holds_out_last_session():
    m, y = meta_trials()
    folds = splits.honest_split(m, y, "cross-session", SEED)
    assert len(folds) == 3
    for f in folds:
        assert set(m.iloc[f.test]["session"]) == {"1test"}
        assert set(m.iloc[f.train]["session"]) == {"0train"}
        assert len(set(m.iloc[np.concatenate([f.train, f.test])]["subject"])) == 1


def test_within_session_run_blocked():
    m, y = meta_trials(sessions=("1",))
    folds = splits.honest_split(m, y, "within-session", SEED)
    for f in folds:
        assert not set(m.iloc[f.train]["run"]) & set(m.iloc[f.test]["run"])


def test_contiguous_guard_distance():
    order = np.arange(100, dtype=np.int64)
    for tr, te in splits.contiguous_guarded_folds(order, 5, 2):
        assert len(np.intersect1d(tr, te)) == 0
        assert np.min(np.abs(tr[:, None] - te[None, :])) > 2 * 2


def test_within_session_single_run_uses_guarded_blocks():
    m, y = meta_trials(sessions=("1",), runs=("1",), per_run=60)
    folds = splits.honest_split(m, y, "within-session", SEED)
    assert all("within-blocks" in f.name for f in folds)


def test_infer_claim_and_scope():
    m, _ = meta_subjects()
    assert splits.infer_claim(m, "subject") == "cross-subject"
    m2, _ = meta_trials()
    assert splits.infer_claim(m2, "trial") == "cross-session"
    assert splits.infer_fit_scope("subject") == "pooled"


def test_same_membership():
    m, y = meta_subjects()
    a = splits.honest_split(m, y, "cross-subject", SEED)
    assert splits.same_membership(a, a)
    assert not splits.same_membership(a, splits.naive_split(m, y, "pooled", SEED))


def test_naive_split_is_deterministic():
    m, y = meta_subjects()
    a = splits.naive_split(m, y, "pooled", SEED)
    b = splits.naive_split(m, y, "pooled", SEED)
    assert all(np.array_equal(x.test, z.test) for x, z in zip(a, b, strict=True))
