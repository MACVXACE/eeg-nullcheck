"""check_split on small index arrays (NC-V3-001 M1). The same properties are re-checked on real metadata in
tests/realdata/test_split_real.py."""

import json

import numpy as np
import pytest

from eeg_nullcheck.errors import EvaluationInvalid, WindowsInvalid
from eeg_nullcheck.split import check_split
from eeg_nullcheck.windows import Windows


def windows(start, stop, recording=None, subject=None, **kw):
    n = len(start)
    recording = recording if recording is not None else ["r"] * n
    return Windows.from_columns(y=[0] * n, subject=subject if subject is not None else recording,
                                recording=recording, start=start, stop=stop, **kw)


def codes(report):
    return [f.code for f in report.errors]


def only(report, code):
    [f] = [f for f in report.findings if f.code == code]
    return f


# ------------------------------------------------------------------------------------------------------------- S1
def test_overlap_matches_brute_force_with_mixed_lengths():
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(200):
        n = 24
        start = rng.integers(0, 120, n)
        stop = start + rng.integers(1, 30, n)
        rec = rng.integers(0, 3, n)
        side = rng.permutation(n)
        train, test = side[:12], side[12:]
        w = windows(start, stop, recording=rec)
        want = {int(t) for t in test for r in train
                if rec[t] == rec[r] and start[t] < stop[r] and start[r] < stop[t]}
        report = check_split(w, {"train": train, "test": test}, claim="within-session")
        got = [f for f in report.findings if f.code == "S1"]
        rows = got[0].rows if got else ()
        assert {t for t, _ in rows} == want
        assert all(r in train and rec[t] == rec[r] and start[t] < stop[r] and start[r] < stop[t] for t, r in rows)
        hits += bool(want)
    assert 0 < hits


def test_a_long_early_train_window_is_not_hidden_by_later_short_ones():
    w = windows([0, 10, 20, 50], [100, 12, 22, 60])
    assert only(check_split(w, {"train": [0, 1, 2], "test": [3]}, claim="within-session"), "S1").rows == ((3, 0),)


def test_touching_windows_do_not_overlap_and_have_gap_zero():
    r = check_split(windows([0, 100], [100, 200]), {"train": [0], "test": [1]}, claim="within-session")
    assert codes(r) == []
    assert "0 samples" in only(r, "S4").message


def test_same_sample_numbers_in_different_recordings_do_not_overlap():
    w = windows([0, 0], [100, 100], recording=["a", "b"])
    assert codes(check_split(w, {"train": [0], "test": [1]}, claim="cross-subject")) == []


def test_test_windows_that_overlap_validation_windows_are_errors():
    w = windows([0, 500, 550], [100, 600, 650])
    f = only(check_split(w, {"train": [0], "val": [1], "test": [2]}, claim="within-session"), "S1")
    assert f.rows == ((2, 1),) and "val" in f.message


def test_shared_rows_are_found_even_without_sample_positions():
    w = Windows.from_columns(y=[0, 1, 0], subject=[1, 1, 1], recording=["r"] * 3)
    r = check_split(w, {"train": [0, 1], "test": [1, 2]}, claim="within-session")
    assert only(r, "S1").rows == ((1, 1),)
    assert any("start" in line and "stop" in line for line in r.not_checked)


# -------------------------------------------------------------------------------------------------------- S2 and S3
def test_shared_subject_breaks_a_cross_subject_claim_only():
    w = Windows.from_columns(y=[0] * 4, subject=[1, 1, 1, 2], recording=list("abcd"), session=[0, 1, 2, 0])
    split = {"train": [0, 1], "test": [2, 3]}
    f = only(check_split(w, split, claim="cross-subject"), "S2")
    assert f.units == (1,)
    assert codes(check_split(w, split, claim="cross-session")) == []


def test_session_labels_are_per_subject():
    w = Windows.from_columns(y=[0] * 3, subject=[1, 2, 2], recording=list("abc"), session=[0, 0, 1])
    assert codes(check_split(w, {"train": [0], "test": [1, 2]}, claim="cross-session")) == []
    assert only(check_split(w, {"train": [1, 0], "test": [1]}, claim="cross-session"), "S2").units == ((2, 0),)


def test_run_labels_are_per_subject_and_session():
    w = Windows.from_columns(y=[0] * 3, subject=[1] * 3, recording=list("abc"), session=[0, 1, 1], run=[0, 0, 1])
    assert codes(check_split(w, {"train": [0], "test": [1, 2]}, claim="cross-run")) == []


def test_validation_people_in_the_test_set_are_reported_separately():
    w = Windows.from_columns(y=[0] * 3, subject=[1, 2, 2], recording=list("abc"))
    r = check_split(w, {"train": [0], "val": [1], "test": [2]}, claim="cross-subject")
    assert codes(r) == ["S3"] and r.errors[0].units == (2,)


def test_a_claim_whose_column_is_missing_raises_instead_of_passing():
    w = Windows.from_columns(y=[0, 0], subject=[1, 1], recording=["a", "b"], run=[0, 1])
    with pytest.raises(WindowsInvalid, match="session"):
        check_split(w, {"train": [0], "test": [1]}, claim="cross-session")
    with pytest.raises(WindowsInvalid, match="session"):
        check_split(w, {"train": [0], "test": [1]}, claim="cross-run")
    with pytest.raises(ValueError, match="cross-planet"):
        check_split(w, {"train": [0], "test": [1]}, claim="cross-planet")


def test_a_run_with_two_recording_labels_is_reported_as_not_checked():
    """Overlap between two pieces of one run is invisible, so S1 must not look complete."""
    w = windows([0, 50], [100, 150], recording=["part1", "part2"], subject=[1, 1], session=[0, 0], run=[0, 0])
    r = check_split(w, {"train": [0], "test": [1]}, claim="within-session")
    assert any("more than one recording" in line for line in r.not_checked)


# ------------------------------------------------------------------------------------------------------------- S4
def test_gap_is_the_smallest_on_either_side_and_in_seconds_when_the_rate_is_known():
    w = windows([0, 1000, 1700], [100, 1100, 1800], sfreq=250.0)
    f = only(check_split(w, {"train": [0, 2], "test": [1]}, claim="within-session"), "S4")
    assert f.level == "info" and "600 samples (2.4 s)" in f.message


# --------------------------------------------------------------------------------------------------- folds and rows
def test_folds_are_numbered_and_masks_and_arrays_agree():
    w = windows([0, 50, 200, 250], [100, 150, 300, 350])
    r = check_split(w, [{"train": [0, 1], "test": [2]}, {"train": [0], "test": [1]}], claim="within-session")
    assert [(f.code, f.fold) for f in r.errors] == [("S1", 1)]
    mask = np.array([True, False, False, False])
    one = check_split(w, {"train": mask, "test": np.array([1])}, claim="within-session")
    assert one.errors[0].rows == ((1, 0),) and one.errors[0].fold is None


@pytest.mark.parametrize("split, match", [
    ({"train": [0]}, "test"),
    ({"train": [0], "test": []}, "test is empty"),
    ({"train": [0], "test": [4]}, "outside 0..3"),
    ({"train": [0], "test": [-1]}, "outside 0..3"),
    ({"train": [0, 0], "test": [1]}, "repeats"),
    ({"train": [0.0], "test": [1]}, "integer"),
    ({"train": np.array([True, False]), "test": [1]}, "mask"),
    ({"train": [0], "test": [1], "valid": [2]}, "valid"),
    ([], "no folds"),
])
def test_bad_splits_raise_with_the_reason(split, match):
    with pytest.raises(WindowsInvalid, match=match):
        check_split(windows([0, 1, 2, 3], [1, 2, 3, 4]), split, claim="within-session")


# --------------------------------------------------------------------------------------------------------- Report
def test_report_raises_on_errors_and_keeps_the_evidence():
    r = check_split(windows([0, 50, 500], [100, 150, 600]), {"train": [0], "test": [1, 2]}, claim="within-session")
    assert [f.code for f in r.findings] == ["S1"]  # no "smallest gap" beside an overlap
    with pytest.raises(EvaluationInvalid, match="S1"):
        r.raise_for_errors()
    doc = json.loads(r.to_json())
    assert doc["claim"] == "within-session"
    assert next(f for f in doc["findings"] if f["code"] == "S1")["rows"] == [[1, 0]]


def test_a_clean_report_still_prints_what_was_not_checked():
    w = Windows.from_columns(y=[0, 0], subject=[1, 2], recording=["a", "b"])
    r = check_split(w, {"train": [0], "test": [1]}, claim="cross-subject")
    r.raise_for_errors()
    text = str(r)
    assert "No errors found" in text and "Not checked" in text and "start" in text
    assert "valid" not in text.lower() and "pass" not in text.lower()


def test_numpy_values_survive_json():
    w = Windows.from_columns(y=np.zeros(2), subject=np.array([3, 3]), recording=np.array(["a", "b"]))
    r = check_split(w, {"train": [0], "test": [1]}, claim="cross-subject")
    assert json.loads(r.to_json())["findings"][0]["units"] == [3]


def test_row_order_and_negative_positions_do_not_change_the_answer():
    start = np.array([-300, -200, -50, 0, 90, 400])
    shift = np.array([3, 0, 5, 1, 4, 2])
    a = check_split(windows(start, start + 100), {"train": [0, 2, 4], "test": [1, 3, 5]}, claim="within-session")
    b = check_split(windows(start[shift], (start + 100)[shift]),
                    {"train": np.flatnonzero(np.isin(shift, [0, 2, 4])), "test": np.flatnonzero(shift % 2)},
                    claim="within-session")
    assert {i for i, _ in a.errors[0].rows} == {3}
    assert {shift[i] for i, _ in b.errors[0].rows} == {3}


def test_a_window_listed_twice_is_found_across_the_split():
    r = check_split(windows([0, 0, 500], [100, 100, 600]), {"train": [0], "test": [1, 2]}, claim="within-session")
    assert r.errors[0].rows == ((1, 0),)


def test_the_displayed_object_is_the_printed_report():
    """In a notebook the last expression is shown with repr()."""
    r = check_split(windows([0, 50, 500], [100, 150, 600]), {"train": [0], "test": [1, 2]}, claim="within-session")
    assert repr(r) == str(r) and "Finding(" not in repr(r)
    assert repr(r.findings[0]) == str(r.findings[0])
