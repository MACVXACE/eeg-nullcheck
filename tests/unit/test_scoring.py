"""Count-table balanced accuracy equals sklearn's (label arrays constructed to verify a math property)."""

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from eeg_nullcheck.probes import scoring

Y = np.array(["A", "A", "C", "C", "A", "C", "A", "C", "C", "A", "A", "C"], dtype=object)
P = np.array(["A", "C", "C", "C", "A", "A", "A", "C", "A", "A", "C", "C"], dtype=object)
S = np.array(["s1"] * 4 + ["s2"] * 4 + ["s3"] * 4, dtype=object)
ALL = np.ones(len(Y), dtype=bool)


def test_pooled_equals_sklearn():
    t = scoring.count_table(Y, P, ALL, S, ["A", "C"])
    assert np.isclose(scoring.score(t, "pooled"), balanced_accuracy_score(Y, P))


def test_per_subject_median():
    t = scoring.count_table(Y, P, ALL, S, ["A", "C"])
    per = [balanced_accuracy_score(Y[S == s], P[S == s]) for s in ("s1", "s2", "s3")]
    assert np.isclose(scoring.score(t, "per-subject"), np.median(per))


def test_untested_rows_ignored_and_duplicate_rows_count_twice():
    tested = ALL.copy()
    tested[:4] = False
    t = scoring.count_table(Y, P, tested, S, ["A", "C"])
    assert np.isclose(scoring.score(t, "pooled"), balanced_accuracy_score(Y[4:], P[4:]))
    rows = scoring.rows_for(t, np.array(["s2", "s2"]))
    assert np.isclose(scoring.score(t, "pooled", rows), balanced_accuracy_score(Y[4:8], P[4:8]))


def test_missing_class_excluded_like_sklearn():
    t = scoring.count_table(Y[:2], P[:2], ALL[:2], S[:2], ["A", "C"])
    assert np.isclose(scoring.score(t, "pooled"), 0.5)  # only class A present: recall(A) = 1/2
