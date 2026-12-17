"""Combinatorial properties of permutation schemes, p-values and seeding (CLAUDE.md §1: index/label
arrays constructed here only to verify mathematical properties)."""

import numpy as np

from eeg_nullcheck.core import stats

SUBJ = np.repeat(np.array(["s1", "s2", "s3", "s4", "s5", "s6"]), 4)
YS = np.repeat(np.array(["A", "A", "A", "C", "C", "C"]), 4)
RUN = np.repeat(np.array(["r1", "r2", "r3"]), 8)
YT = np.tile(np.array(["L", "R", "L", "R", "L", "L", "R", "R"]), 3)


def test_subject_permutation_keeps_labels_constant_within_subject_and_multiset():
    for k in range(20):
        new = stats.permute_labels_by_subject(YS, SUBJ, stats.make_rng(1, "t", k))
        for s in np.unique(SUBJ):
            assert len(set(new[SUBJ == s])) == 1
        assert sorted(new.tolist()) == sorted(YS.tolist())


def test_within_run_permutation_keeps_per_run_counts():
    for k in range(20):
        new = stats.permute_labels_within_run(YT, RUN, stats.make_rng(1, "w", k))
        for r in np.unique(RUN):
            assert sorted(new[RUN == r].tolist()) == sorted(YT[RUN == r].tolist())


def test_p_value_formula():
    assert stats.p_value(np.array([0.1, 0.2, 0.9]), 0.5) == 2 / 4
    assert stats.p_value(np.zeros(200), 1.0) == 1 / 201


def test_seeding_is_deterministic_and_keyed():
    a = stats.make_rng(7, "x", 1).integers(0, 10**9, 5)
    b = stats.make_rng(7, "x", 1).integers(0, 10**9, 5)
    c = stats.make_rng(7, "x", 2).integers(0, 10**9, 5)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert stats.derive_int_seed(7, "naive", "s1") == stats.derive_int_seed(7, "naive", "s1")


def test_bootstrap_resamples_subjects():
    lo, hi, dist = stats.subject_bootstrap(lambda ch: float(len(np.unique(ch))), SUBJ,
                                           stats.make_rng(3, "b"), 200)
    assert dist.shape == (200,) and 1 <= lo <= hi <= 6
    idx = stats.expand_subject_indices(np.array(["s1", "s1"]), SUBJ)
    assert len(idx) == 8


def test_lag1_agreement():
    y = np.array(["L", "L", "R", "R", "L", "R"])
    run = np.array(["a"] * 6)
    assert stats.lag1_agreement(y, run, np.arange(6)) == 2 / 5
