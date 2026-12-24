"""check_reliance bookkeeping on index-coded arrays (NC-V3-001 M3): X[i, c, :] = i, so a "model" can read which window
each channel came from. Sinusoids verify the band split. Whether it works on EEG is decided in tests/realdata."""

import tracemalloc

import numpy as np
import pytest

from eeg_nullcheck import reliance
from eeg_nullcheck.errors import WindowsInvalid
from eeg_nullcheck.reliance import Band, Channels, check_reliance
from eeg_nullcheck.windows import Windows

T = 50


def data(n_subjects=6, per=12, channels=3):
    """Two extra training subjects first, so test rows are not simply 0..n."""
    subject = np.repeat(np.arange(n_subjects + 2), per)
    y = np.tile([0, 0, 1, 1], len(subject) // 4)
    w = Windows.from_columns(y=y, subject=subject, recording=subject)
    test = np.flatnonzero(subject >= 2)
    X = np.broadcast_to(test[:, None, None], (len(test), channels, T)).astype("float32")
    return w, test, X, lambda x, c=0: y[x[:, c, 0].astype(int)]


def get(report, code):
    return [f for f in report.findings if f.code == code]


def run(w, test, X, predict, nuisances, **kw):
    return check_reliance(predict, X, w, test=test, sfreq=100, nuisances=nuisances, **kw)


def test_a_channel_the_model_never_reads_has_a_drop_of_exactly_zero():
    w, test, X, model = data()
    [f] = get(run(w, test, X, model, [Channels([1, 2])]), "R1")
    assert f.values["drop"] == f.values["lo"] == f.values["hi"] == 0.0 and f.values["detected"] is False
    assert "no drop detected" in f.message


def test_swapping_every_channel_the_model_reads_equals_the_whole_window_swap():
    w, test, X, model = data()
    r = run(w, test, X, model, [Channels([0])])
    [whole], [f] = get(r, "W1"), get(r, "R1")
    assert whole.values["drop"] == f.values["drop"] > 0
    assert (whole.values["lo"], whole.values["hi"]) == (f.values["lo"], f.values["hi"])
    assert f.values["share"] == 1.0 and f.values["detected"] is True and "100% of the whole-window drop" in f.message


def test_donors_come_from_the_same_recording_and_only_the_named_channels_change():
    w, test, X, model = data()
    seen = []

    def spy(x):
        seen.append(x.copy())
        return model(x)

    run(w, test, X, spy, [Channels(["b"])], ch_names=["a", "b", "c"], batch_size=len(test))
    subject = w.table["subject"].to_numpy()
    swapped = [x for x in seen if not np.array_equal(x[:, 0], x[:, 1])]
    assert len(swapped) == reliance.SWAPS == len({x[:, 1, 0].tobytes() for x in swapped})  # a new pairing each time
    for x in swapped:
        own, donor = x[:, 0, 0].astype(int), x[:, 1, 0].astype(int)
        assert np.array_equal(own, test) and np.array_equal(x[:, 2], x[:, 0])
        assert np.array_equal(subject[own], subject[donor]) and sorted(donor) == sorted(own)
        assert (x[:, 1] == x[:, 1, :1]).all() and x.dtype == np.float32


def test_batches_do_not_change_the_result_and_the_input_is_untouched():
    w, test, X, model = data()
    X = X.copy()
    before = X.copy()
    a, b = (run(w, test, X, model, [Channels([0]), Band(10, 20)], batch_size=k).to_json() for k in (7, 1000))
    assert a == b and np.array_equal(X, before)


def test_labels_constant_in_every_recording_are_not_checked_and_nothing_is_predicted():
    w = Windows.from_columns(y=np.repeat([0, 1] * 4, 5), subject=np.repeat(np.arange(8), 5),
                             recording=np.repeat(np.arange(8), 5))
    r = run(w, np.arange(40), np.zeros((40, 2, T)), lambda x: pytest.fail("predict was called"), [Channels([0])])
    assert r.findings == ()
    assert "NOT evaluated on any of the 40 test windows" in str(r)
    assert "Nothing was evaluated" in str(r) and "No errors found" not in str(r)
    assert any("every recording has a single label" in line for line in r.not_checked)
    assert "no drop" not in str(r)


def test_recordings_with_one_label_are_left_out_and_counted():
    w, test, X, _ = data(7)
    y = w.y.copy()
    y[test[:12]] = 0
    w = Windows.from_columns(y=y, subject=w.table["subject"], recording=w.table["recording"])
    r = run(w, test, X, lambda x: y[x[:, 0, 0].astype(int)], [Channels([0])])
    [whole], [f] = get(r, "W1"), get(r, "R1")
    for finding in (whole, f):
        assert "on 72 of 84 test windows (86%)" in finding.message
        assert (finding.values["windows"], finding.values["test_windows"]) == (72, 84)
    assert "from 6 test subjects" in whole.message
    assert whole.values["score"] == 1.0 and f.values["drop"] == whole.values["drop"] > 0  # rows stay aligned
    assert any("12 of 84 test windows" in line for line in r.not_checked)


def test_a_model_without_within_recording_signal_is_not_checked():
    w, test, X, _ = data()
    r = run(w, test, X, lambda x: np.zeros(len(x), dtype=int), [Channels([0])])
    assert get(r, "R1") == [] and "no drop detected" not in str(r)
    assert any("no component can show a drop" in line for line in r.not_checked)


def test_fewer_than_six_subjects_get_numbers_but_no_conclusion():
    w, test, X, model = data(3)
    r = run(w, test, X, model, [Channels([0]), Channels([1])])
    for f in r.findings:
        assert f.values["lo"] is None and f.values.get("detected") is None and "detected" not in f.message
    assert "3 test subjects cannot support" in str(r)


def test_wording_never_claims_that_a_component_is_unused():
    w, test, X, model = data()
    [f] = get(run(w, test, X, model, [Channels([1])]), "R1")
    assert "does not show that the model ignores it" in f.message
    assert "not used" not in f.message and "unused" not in f.message
    assert "No errors found" not in str(run(w, test, X, model, [Channels([1])]))  # it never looks for errors


def test_a_model_that_is_not_in_evaluation_mode_raises():
    w, test, X, model = data()
    calls = []

    def dropout(x):
        calls.append(1)
        return model(x) ^ (np.arange(len(x)) % 5 == len(calls) % 5)

    with pytest.raises(WindowsInvalid, match="eval"):
        run(w, test, X, dropout, [Channels([0])])


# ------------------------------------------------------------------------------------------------------ band split
def test_band_split_takes_the_band_and_leaves_the_rest():
    fs, n = 250.0, 500
    t = np.arange(n) / fs
    inside, outside, slope = np.sin(2 * np.pi * 20 * t), np.sin(2 * np.pi * 60 * t), 5 * t
    got = Band(13, 30).extract((inside + outside + slope)[None, None], fs)[0, 0]
    middle = slice(75, -75)
    assert np.abs(got - inside)[middle].max() < 0.05
    assert abs(got[0]) < 1e-12 and abs(got[-1]) < 1e-12  # tapered: a swap cannot add a jump at the window edge


def test_a_band_swap_replaces_the_band_and_keeps_everything_else():
    t = np.arange(500) / 250
    alpha, line = np.sin(2 * np.pi * 20 * t)[None, None], np.sin(2 * np.pi * 60 * t)[None, None]
    got = reliance._swapper(Band(13, 30), [], 250.0)(alpha + line, 3 * alpha - line)
    assert np.abs(got - (3 * alpha + line))[..., 75:-75].max() < 0.05


def test_unclean_split_is_not_checked(monkeypatch):
    w, test, X, model = data()
    X = X + np.sin(2 * np.pi * 15 * np.arange(T) / 100, dtype="float32") * 0.1
    ok = run(w, test, X, lambda x: model(np.round(x)), [Band(10, 20)])
    assert "collateral" in get(ok, "R1")[0].values
    monkeypatch.setattr(reliance, "MAX_COLLATERAL", -1.0)
    r = run(w, test, X, lambda x: model(np.round(x)), [Band(10, 20)])
    assert get(r, "R1") == [] and any("NOT evaluated" in line and "disturbs other" in line for line in r.not_checked)


# ---------------------------------------------------------------------------------------------------------- inputs
@pytest.mark.parametrize("nuisances, match", [
    ([], "no nuisances"),
    ([Band(20, 60)], "between 0 and 50"),
    ([Band(20, 10)], "between 0 and 50"),
    ([Band(10.1, 10.2)], "no frequency"),
    ([Channels(["Fp1"])], "ch_names"),
    ([Channels([])], "no channels"),
    ([Channels([3])], "channel 3"),
])
def test_bad_nuisances_raise(nuisances, match):
    w, test, X, model = data()
    with pytest.raises(WindowsInvalid, match=match):
        run(w, test, X, model, nuisances)


def test_bad_arrays_raise():
    w, test, X, model = data()
    with pytest.raises(WindowsInvalid, match="Fz"):
        run(w, test, X, model, [Channels(["Fz"])], ch_names=["a", "b", "c"])
    with pytest.raises(WindowsInvalid, match="windows, channels, times"):
        run(w, test, X[:, 0], model, [Channels([0])])
    with pytest.raises(WindowsInvalid, match="71 windows for 72"):
        run(w, test, X[1:], model, [Channels([0])])
    with pytest.raises(WindowsInvalid, match="NaN"):
        run(w, test, np.where(X == test[3], np.nan, X), lambda x: np.zeros(len(x), int), [Channels([0])])
    with pytest.raises(WindowsInvalid, match=r"one label per window.*argmax"):
        run(w, test, X, lambda x: np.zeros((len(x), 2)), [Channels([0])])
    with pytest.raises(WindowsInvalid, match="must be an array"):
        run(w, test, list(X), model, [Channels([0])])
    with pytest.raises(WindowsInvalid, match="floating-point"):  # a swapped band cast back to integers is not the band
        run(w, test, X.astype("int16"), model, [Band(10, 20)])
    with pytest.raises(WindowsInvalid, match="ch_names has 'a' twice"):
        run(w, test, X, model, [Channels(["a"])], ch_names=["a", "a", "b"])


def test_predict_may_return_a_list_change_its_input_and_needs_no_special_memory_layout():
    w, test, X, model = data()
    want = run(w, test, X, model, [Channels([0]), Band(10, 20)]).to_json()
    seen = []

    def rough(x):
        seen.append((x.flags.c_contiguous, x.flags.writeable, x.dtype))
        labels = model(x).tolist()
        x[:] = 0
        return labels

    given = np.asfortranarray(X)
    assert run(w, test, given, rough, [Channels([0]), Band(10, 20)]).to_json() == want
    assert np.array_equal(given, X) and set(seen) == {(True, True, np.dtype("float32"))}


def test_collateral_of_large_windows_is_computed_in_small_pieces():
    x = np.sin(np.arange(32 * 64 * 4000, dtype="float32") * 0.7).reshape(32, 64, 4000)
    rows, donor = np.arange(32), np.arange(32)[::-1]
    tracemalloc.start()
    whole = reliance._collateral(x, rows, donor, Band(8, 30), 250, 32)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 150e6  # one batch of 32 at once needs more than 500 MB
    assert whole == pytest.approx(reliance._collateral(x, rows, donor, Band(8, 30), 250, 1))


def test_a_band_drop_below_the_resolution_is_never_called_reliance():
    """An interval that excludes zero is not enough: swapping any band leaks a little into the others."""
    small, large = (reliance._finding(Band(8, 13), (d, d / 2, 2 * d), 0.2, 0.05) for d in (0.009, 0.011))
    assert small.values["detected"] is False and "below the 0.01 a band swap can resolve" in small.message
    assert "loses accuracy without it" not in small.message
    assert large.values["detected"] is True
    exact = reliance._finding(Channels([0]), (0.009, 0.004, 0.02), 0.2, None)  # a channel swap leaks nothing
    assert exact.values["detected"] is True
