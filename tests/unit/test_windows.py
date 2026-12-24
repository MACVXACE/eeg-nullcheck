"""Windows: the provenance table (NC-V3-001 M1). Index and label arrays only; real recordings are in tests/realdata."""

import numpy as np
import pandas as pd
import pytest

from eeg_nullcheck.errors import WindowsInvalid
from eeg_nullcheck.windows import Windows

COLS = {"y": ["a", "b", "a", "b"], "subject": [1, 1, 2, 2], "recording": ["r1", "r1", "r2", "r2"]}


def test_required_columns_are_enough_and_absent_ones_stay_absent():
    w = Windows.from_columns(**COLS)
    assert len(w) == 4
    assert list(w.table.columns) == ["y", "subject", "recording"]
    assert list(w.y) == ["a", "b", "a", "b"]


def test_all_columns_are_kept_in_row_order_with_a_clean_index():
    s = pd.Series([0, 10, 0, 10], index=[7, 7, 8, 8])  # a concatenated index must not reorder or misalign rows
    w = Windows.from_columns(**COLS, start=s, stop=s + 10, session=[0, 0, 0, 0], run=[0, 0, 0, 0], sfreq=250.0)
    assert list(w.table.index) == [0, 1, 2, 3]
    assert list(w.table["stop"]) == [10, 20, 10, 20]
    assert w.sfreq == 250.0


@pytest.mark.parametrize("change, match", [
    ({"subject": [1, 1, 2]}, "subject has 3 rows"),
    ({"subject": [1, 1, 2, None]}, "subject.*missing"),
    ({"y": ["a", "b", None, "b"]}, "y.*missing"),
    ({"start": [0, 1, 2, 3]}, "start and stop"),
    ({"start": [0, 1, 2, 3], "stop": [1, 2, 3, 3]}, "stop must be greater than start.*row 3"),
    ({"start": [0, 1.5, 2, 3], "stop": [4, 5, 6, 7]}, "whole sample numbers"),
    ({"start": [0, 1, np.nan, 3], "stop": [4, 5, 6, 7]}, "start.*missing"),
    ({"y": [], "subject": [], "recording": []}, "no windows"),
    ({"y": [[1, 2]] * 4}, "one value per window"),
    ({"sfreq": 0.0}, "sfreq"),
])
def test_bad_columns_raise_with_the_reason(change, match):
    with pytest.raises(WindowsInvalid, match=match):
        Windows.from_columns(**{**COLS, **change})


@pytest.mark.parametrize("change, column", [
    ({"recording": ["r", "r", "r", "r"]}, "subject"),
    ({"session": [0, 1, 0, 0]}, "session"),
    ({"run": [0, 1, 0, 0]}, "run"),
])
def test_a_recording_shared_by_two_subjects_sessions_or_runs_raises(change, column):
    """Recording ids such as "run_0" reused across subjects would invent overlaps."""
    with pytest.raises(WindowsInvalid, match=rf"more than one {column}"):
        Windows.from_columns(**{**COLS, **change})


def test_table_cannot_be_changed_through_the_input_arrays():
    y = np.array(["a", "b", "a", "b"])
    w = Windows.from_columns(y=y, subject=COLS["subject"], recording=COLS["recording"])
    y[0] = "b"
    assert w.y[0] == "a"


@pytest.mark.parametrize("change, match", [
    ({"subject": [1, 1, "1", "1"]}, "subject mixes text and numbers"),
    ({"subject": pd.Series([1, 1, "1", "1"], dtype=object)}, "subject mixes text and numbers"),
    ({"y": ["0", "1", 0, 1]}, "y mixes text and numbers"),
    ({"subject": ["a", "a", float("nan"), float("nan")]}, "subject has missing values, first at row 2"),
    ({"subject": ["a", "a", "", ""]}, "subject has empty text, first at row 2"),
    ({"session": ["1", "1", " ", " "]}, "session has empty text, first at row 2"),
    ({"start": [0, 1, 2, 3], "stop": [4, 5, 6, np.inf]}, "stop must hold whole sample numbers"),
])
def test_ids_that_would_hide_a_shared_subject_raise(change, match):
    """A person stored as 1 in one table and "1" in another would count as two people and pass every check."""
    with pytest.raises(WindowsInvalid, match=match):
        Windows.from_columns(**{**COLS, **change})


def test_text_ids_of_any_container_are_accepted():
    for wrap in (list, np.array, pd.Series, pd.Categorical, lambda v: np.array(v, dtype=object)):
        w = Windows.from_columns(y=[0, 1, 0, 1], subject=wrap(["a", "a", "b", "b"]), recording=wrap(list("rrss")))
        assert list(w.table["subject"]) == ["a", "a", "b", "b"]
