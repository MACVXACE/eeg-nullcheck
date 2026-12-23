"""No-EEG floors on small label and index arrays (NC-V3-001 M2). Real recordings are in tests/realdata."""

import numpy as np
import pytest

from eeg_nullcheck.floor import floor_predictions
from eeg_nullcheck.windows import Windows


def table(subject, recording=None, start=None, length=10):
    n = len(subject)
    kw = {} if start is None else {"start": start, "stop": np.asarray(start) + length}
    w = Windows.from_columns(y=[0] * n, subject=subject, recording=recording or subject, **kw)
    return w.table.drop(columns="y")


def predict(name, t, y_train, train, test):
    return floor_predictions(t, np.asarray(y_train), np.asarray(train), np.asarray(test))[name]


def test_group_uses_the_recording_then_the_subject_then_the_overall_majority():
    t = table(subject=[1, 1, 1, 1, 1, 2, 2, 2, 1, 3], recording=["a", "a", "b", "b", "b", "c", "c", "c", "d", "e"])
    #                 train 0..7                                         test: "a", new recording of 1, new subject
    labels, known = predict("group", t, ["x", "x", "y", "y", "y", "y", "y", "y"], range(8), [0, 8, 9])
    assert list(labels) == ["x", "y", "y"]
    assert list(known) == [True, True, False]


def test_position_learns_a_fixed_order_across_subjects():
    t = table(subject=[1] * 4 + [2] * 4 + [3] * 4, start=[0, 10, 20, 30, 500, 510, 520, 530, 90, 100, 110, 120])
    labels, known = predict("position", t, [0, 0, 1, 1] * 2, range(8), range(8, 12))
    assert list(labels) == [0, 0, 1, 1] and known.all()  # time is counted from each recording's first window


def test_neighbour_is_the_nearest_training_window_of_the_same_recording():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = 30
        rec = rng.integers(0, 4, n)
        start = rng.integers(0, 500, n)
        y = rng.integers(0, 3, n)
        order = rng.permutation(n)
        train, test = order[:20], order[20:]
        labels, known = predict("neighbour", table(rec.tolist(), start=start), y[train], train, test)
        for t, label, ok in zip(test, labels, known, strict=True):
            same = [i for i in train if rec[i] == rec[t]]
            assert ok == bool(same)
            if same:
                best = min(abs(start[i] - start[t]) for i in same)
                assert label in {y[i] for i in same if abs(start[i] - start[t]) == best}


def test_only_the_group_floor_is_available_without_positions():
    assert set(floor_predictions(table([1, 2]), np.array([0]), np.array([0]), np.array([1]))) == {"group"}


def test_floors_never_receive_a_label_column():
    t = table([1, 2]).assign(y=[0, 1])
    with pytest.raises(ValueError, match="labels"):
        floor_predictions(t, np.array([0]), np.array([0]), np.array([1]))
