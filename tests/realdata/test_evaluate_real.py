"""check_predictions and compare on real EEG and real predictions (NC-V3-001 M2 gate).

The decoder is deliberately small: LDA on per-channel log-variance, fitted on training rows only. Its scores are not
results; tests assert properties only.
"""

import numpy as np
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

import eeg_nullcheck as nc
from eeg_nullcheck.core.splits import honest_split, naive_split


def windows(ds, **kw):
    m = ds.meta
    return nc.Windows.from_columns(y=ds.y, subject=m["subject"], **kw)


def fit_predict(x, y, train, test):
    return LinearDiscriminantAnalysis().fit(x[train], y[train]).predict(x[test])


def get(report, code):
    return next(f for f in report.findings if f.code == code)


def check_group_floor(ds):
    x, y = np.log(ds.eeg.var(axis=2)), np.asarray(ds.y)
    w = windows(ds, recording=ds.meta["subject"])
    out = {}
    for name, folds in (("naive", naive_split(ds.meta, ds.y, "pooled", 0)),
                        ("honest", honest_split(ds.meta, ds.y, "cross-subject", 0))):
        train, test = [f.train for f in folds], [f.test for f in folds]
        pred = [fit_predict(x, y, a, b) for a, b in zip(train, test, strict=True)]
        out[name] = nc.check_predictions(w, pred, train=train, test=test, claim="cross-subject")
    naive, honest = out["naive"], out["honest"]
    assert get(naive, "F1").values["floor"] == 1.0 and get(naive, "F1").values["known"] == 1.0
    assert get(naive, "F1").values["difference"] <= 0
    assert "S2" in {f.code for f in naive.errors}
    assert honest.errors == () and get(honest, "F1").values["known"] == 0.0
    assert get(honest, "F1").values["floor"] < 1.0
    assert get(honest, "E1").values["lo"] is not None  # 10 or more subjects


def test_group_floor_is_one_on_ds004504_naive_folds_subset(ds004504_subset):
    check_group_floor(ds004504_subset)


def test_group_floor_is_one_on_ds004504_naive_folds_full(ds004504_full):
    check_group_floor(ds004504_full)


@pytest.fixture(scope="module")
def bnci(bnci_all):
    m = bnci_all.meta
    w = windows(bnci_all, session=m["session"], run=m["run"], start=m["cue_sample"], stop=m["cue_sample"] + 500,
                recording=m["subject"].astype(str) + "/" + m["session"] + "/" + m["run"])
    return w, np.log(bnci_all.eeg.var(axis=2)), np.asarray(bnci_all.y), m["subject"].to_numpy()


def test_a_three_subject_test_set_refuses_an_interval(bnci):
    w, x, y, subject = bnci
    train, test = np.flatnonzero(subject <= 6), np.flatnonzero(subject >= 7)
    pred, small = fit_predict(x, y, train, test), fit_predict(x[:, :3], y, train, test)
    r = nc.check_predictions(w, pred, train=train, test=test, claim="cross-subject", y_true=y[test])
    assert r.errors == ()
    assert set(get(r, "E1").values["per_subject"]) == {"7", "8", "9"}
    c = nc.compare(w, pred, small, test=test, claim="cross-subject")
    for f in (*r.findings, *c.findings):
        assert f.values.get("lo") is None and f.values.get("hi") is None and f.values.get("p") is None
    for report in (r, c):
        assert "3 test subjects cannot support a population claim" in str(report)


def test_nine_left_out_subjects_give_an_interval_and_an_exact_p(bnci):
    w, x, y, subject = bnci
    train, test = ([np.flatnonzero((subject == s) == held) for s in range(1, 10)] for held in (False, True))
    a = [fit_predict(x, y, i, j) for i, j in zip(train, test, strict=True)]
    b = [fit_predict(x[:, :3], y, i, j) for i, j in zip(train, test, strict=True)]
    v = get(nc.check_predictions(w, a, train=train, test=test, claim="cross-subject"), "E1").values
    assert v["lo"] < v["score"] < v["hi"] and len(v["per_subject"]) == 9
    p = get(nc.compare(w, a, b, test=test, claim="cross-subject"), "C1").values["p"]
    assert p >= 2 / 2**9 and (p * 2**9).is_integer()


def test_neighbour_floor_sees_overlapping_windows_of_real_trials(bnci):
    """Two half-overlapping windows per real trial. Shuffled, a window's twin is usually in training."""
    w, _, y, subject = bnci
    t, one = w.table, subject == 1
    start = np.concatenate([t["start"][one], t["start"][one] + 250])
    twice = nc.Windows.from_columns(y=np.tile(y[one], 2), start=start, stop=start + 500,
                                    **{c: np.tile(t[c][one], 2) for c in ("subject", "recording", "session", "run")})
    order = np.random.default_rng(0).permutation(len(twice))
    cut = len(order) // 5
    shuffled = {"test": order[:cut], "train": order[cut:]}
    last = (twice.table["run"] == twice.table["run"].max()).to_numpy()
    blocked = {"test": last, "train": ~last}
    floors = {}
    for name, s in (("shuffled", shuffled), ("blocked", blocked)):
        r = nc.check_predictions(twice, twice.y[s["test"]], claim="cross-run", **s)
        floors[name] = get(r, "F3").values
    assert floors["shuffled"]["known"] == 1.0 and floors["blocked"]["known"] == 0.0
    assert floors["shuffled"]["floor"] > 0.75 > floors["blocked"]["floor"]
