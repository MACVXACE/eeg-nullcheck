"""check_predictions and compare on small label arrays (NC-V3-001 M2). Real recordings are in tests/realdata."""

import json
from itertools import product

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score

from eeg_nullcheck.errors import WindowsInvalid
from eeg_nullcheck.evaluate import check_predictions, compare, sign_flip_p
from eeg_nullcheck.windows import Windows


def data(n_subjects, per=8, repeat=1):
    """Subjects 0.. each with `per` alternating labels; the first 2 train, the rest test. Predictions are wrong on a
    subject-dependent number of windows."""
    subject = np.repeat(np.arange(n_subjects + 2), per * repeat)
    within = np.tile(np.repeat(np.arange(per), repeat), n_subjects + 2)
    y = within % 2
    w = Windows.from_columns(y=y, subject=subject, recording=subject, start=np.arange(len(y)) * 10,
                             stop=np.arange(len(y)) * 10 + 10)
    test = np.flatnonzero(subject >= 2)
    wrong = within[test] < subject[test] % 4
    return w, np.flatnonzero(subject < 2), test, np.where(wrong, 1 - y[test], y[test])


def get(report, code):
    return next(f for f in report.findings if f.code == code)


def flat(text):
    return " ".join(str(text).split())


# ------------------------------------------------------------------------------------------------- check_predictions
def test_score_is_balanced_accuracy_and_floors_are_paired_with_it():
    w, train, test, pred = data(8)
    r = check_predictions(w, pred, train=train, test=test, claim="cross-subject")
    e = get(r, "E1")
    assert e.values["score"] == pytest.approx(balanced_accuracy_score(w.y[test], pred))
    assert e.values["lo"] <= e.values["score"] <= e.values["hi"]
    assert e.values["per_subject"]["2"] == pytest.approx(balanced_accuracy_score(w.y[test][:8], pred[:8]))
    for code in ("F1", "F2", "F3"):
        v = get(r, code).values
        assert v["difference"] == pytest.approx(e.values["score"] - v["floor"])
        assert v["lo"] <= v["difference"] <= v["hi"]
    assert r.errors == ()


def test_changing_test_labels_leaves_every_floor_prediction_alone():
    """The floor scores move with the labels, the predictions behind them must not."""
    w, train, test, pred = data(8)
    y = w.y.copy()
    y[test] = 1 - y[test]
    flipped = Windows.from_columns(**{c: y if c == "y" else w.table[c] for c in w.table})
    a = check_predictions(w, pred, train=train, test=test, claim="cross-subject")
    b = check_predictions(flipped, 1 - pred, train=train, test=test, claim="cross-subject")
    for code in ("F1", "F2", "F3"):  # two balanced classes: inverting labels inverts the score of a fixed prediction
        assert get(b, code).values["floor"] == pytest.approx(1 - get(a, code).values["floor"])


def test_duplicated_windows_do_not_narrow_the_interval():
    out = []
    for repeat in (1, 5):
        w, train, test, pred = data(8, repeat=repeat)
        v = get(check_predictions(w, pred, train=train, test=test, claim="cross-subject"), "E1").values
        out.append((v["score"], v["lo"], v["hi"]))
    assert out[0] == pytest.approx(out[1])


@pytest.mark.parametrize("n, refused", [(1, True), (5, True), (6, False)])
def test_fewer_than_six_test_subjects_give_no_interval(n, refused):
    w, train, test, pred = data(n)
    r = check_predictions(w, pred, train=train, test=test, claim="cross-subject")
    for f in r.findings:
        if f.code[0] in "EF":
            assert (f.values["lo"] is None) == (f.values["hi"] is None) == refused
            assert ("[" in f.message) != refused
    plural = "s" if n > 1 else ""
    assert (f"{n} test subject{plural} cannot support a population claim" in flat(r)) == refused
    if refused:
        assert all(f"{k}: " in get(r, "E1").message for k in get(r, "E1").values["per_subject"])


def test_split_errors_are_part_of_the_report():
    w, train, test, _ = data(6)
    r = check_predictions(w, w.y[test], train=np.append(train, test[0]), test=test, claim="cross-subject")
    assert {f.code for f in r.errors} == {"S1", "S2"}


def test_floor_text_says_what_the_split_allows_and_never_what_the_model_did():
    w, train, test, pred = data(8)
    f = get(check_predictions(w, pred, train=train, test=test, claim="cross-subject"), "F1")
    assert f.level == "info"
    assert f.message.startswith("group floor: this split lets a model reach 0.500 without EEG")
    assert "0% of test windows" in f.message


def test_subject_level_labels_under_a_shuffled_split_put_the_group_floor_at_one():
    subject = np.repeat(np.arange(8), 6)
    w = Windows.from_columns(y=subject % 2, subject=subject, recording=subject)
    test = np.arange(0, 48, 3)
    r = check_predictions(w, w.y[test], train=np.setdiff1d(np.arange(48), test), test=test, claim="cross-subject")
    assert get(r, "F1").values["floor"] == get(r, "F1").values["known"] == 1.0


def test_missing_positions_list_the_floors_that_were_not_computed():
    w, train, test, pred = data(6)
    bare = Windows.from_columns(y=w.y, subject=w.table["subject"], recording=w.table["recording"])
    r = check_predictions(bare, pred, train=train, test=test, claim="cross-subject")
    assert {f.code for f in r.findings} == {"E1", "F1"}
    assert any("position" in line and "neighbour" in line for line in r.not_checked)


def test_folds_equal_one_pooled_evaluation_of_all_test_rows():
    w, _, _, _ = data(6)
    s = w.table["subject"].to_numpy()
    tests = [np.flatnonzero(s == k) for k in range(8)]
    trains = [np.flatnonzero(s != k) for k in range(8)]
    preds = [np.where(np.arange(8) < k % 3, 1 - w.y[t], w.y[t]) for k, t in enumerate(tests)]
    r = check_predictions(w, preds, train=trains, test=tests, claim="cross-subject")
    assert get(r, "E1").values["score"] == pytest.approx(
        balanced_accuracy_score(w.y[np.concatenate(tests)], np.concatenate(preds)))
    assert len(get(r, "E1").values["per_subject"]) == 8


@pytest.mark.parametrize("change, match", [
    (lambda p: p[:-1], "47 predictions for 48 test windows"),
    (lambda p: np.stack([p, p], 1), "one label per test window.*argmax"),
    (lambda p: np.stack([p, p], 1).tolist(), "y_pred.*one array per fold.*concatenate"),
    (lambda p: [p[:24], p[24:]], "y_pred.*one array per fold.*concatenate"),
    (lambda p: p.astype(str), "labels that are not in y"),
    (lambda p: np.where(np.arange(len(p)) == 0, np.nan, p), "labels that are not in y"),
])
def test_unusable_predictions_raise(change, match):
    w, train, test, pred = data(6)
    with pytest.raises(WindowsInvalid, match=match):
        check_predictions(w, change(pred), train=train, test=test, claim="cross-subject")


def test_y_true_catches_predictions_in_another_order():
    w, train, test, pred = data(6)
    kw = {"train": train, "test": test, "claim": "cross-subject"}
    r = check_predictions(w, pred, y_true=w.y[test], **kw)
    assert not any("order" in line for line in r.not_checked)
    with pytest.raises(WindowsInvalid, match="different order"):
        check_predictions(w, pred[::-1], y_true=w.y[test][::-1], **kw)
    assert any("order" in line for line in check_predictions(w, pred, **kw).not_checked)


def test_y_true_of_folds_must_be_given_per_fold():
    w, train, test, pred = data(6)
    kw = {"train": [train, train], "test": [test[:24], test[24:]], "claim": "cross-subject"}
    preds = [pred[:24], pred[24:]]
    r = check_predictions(w, preds, y_true=[w.y[test[:24]], w.y[test[24:]]], **kw)
    assert not any("order" in line for line in r.not_checked)
    with pytest.raises(WindowsInvalid, match="2 test folds but 1 for y_true"):
        check_predictions(w, preds, y_true=w.y[test], **kw)


def test_a_test_set_without_every_class_says_what_a_constant_answer_scores():
    w, train, test, _ = data(6)
    ones = test[w.y[test] == 1]
    r = check_predictions(w, np.ones(len(ones), int), train=train, test=ones, claim="cross-subject")
    assert get(r, "E1").values["score"] == 1.0
    assert "only 1 of 2 classes" in get(r, "E2").message and "scores 1.000" in get(r, "E2").message
    full = check_predictions(w, w.y[test], train=train, test=test, claim="cross-subject")
    assert "E2" not in {f.code for f in full.findings}


def test_test_classes_that_the_training_rows_lack_are_named_per_fold():
    w, train, test, pred = data(6)
    zeros = train[w.y[train] == 0]
    r = check_predictions(w, [pred[:24], pred[24:]], train=[train, zeros], test=[test[:24], test[24:]],
                          claim="cross-subject")
    assert "test windows of class 1 in fold 1" in get(r, "E2").message and "no training window" in get(r, "E2").message


def test_continuous_targets_are_refused():
    w = Windows.from_columns(y=[0.1, 0.2, 0.35], subject=[1, 2, 3], recording=[1, 2, 3])
    with pytest.raises(WindowsInvalid, match="class labels"):
        check_predictions(w, [0.2], train=[0, 1], test=[2], claim="cross-subject")


def test_fold_count_mismatch_raises():
    w, train, test, pred = data(6)
    with pytest.raises(WindowsInvalid, match="2 test folds"):
        check_predictions(w, [pred], train=[train, train], test=[test, test], claim="cross-subject")


# ------------------------------------------------------------------------------------------------ compare, sign flip
def test_sign_flip_matches_enumeration_and_its_floor():
    d = np.array([0.1, -0.02, 0.05, 0.0, 0.07, 0.03, -0.01])
    flips = [abs(np.dot(s, d)) for s in product((1, -1), repeat=len(d))]
    assert sign_flip_p(d) == np.mean([f >= abs(d.sum()) - 1e-12 for f in flips])
    assert sign_flip_p(np.full(6, 0.2)) == 2 / 2**6
    assert sign_flip_p(np.zeros(6)) == 1.0


def test_compare_reports_the_mean_subject_difference():
    w, _, test, pred = data(8)
    r = compare(w, w.y[test], pred, test=test, claim="cross-subject")
    v = get(r, "C1").values
    per = [1 - balanced_accuracy_score(w.y[test][i:i + 8], pred[i:i + 8]) for i in range(0, len(test), 8)]
    assert v["difference"] == pytest.approx(np.mean(per))
    assert v["p"] == sign_flip_p(np.array(per)) and v["lo"] <= v["difference"] <= v["hi"]
    back = get(compare(w, pred, w.y[test], test=test, claim="cross-subject"), "C1").values
    assert back["difference"] == pytest.approx(-v["difference"]) and back["p"] == v["p"]


def test_compare_refuses_with_few_subjects_and_drops_p_with_many():
    w, _, test, pred = data(3)
    r = compare(w, w.y[test], pred, test=test, claim="cross-subject")
    v = get(r, "C1").values
    assert v["lo"] is v["hi"] is v["p"] is None and len(v["per_subject"]) == 3
    assert "3 test subjects cannot support a population claim" in flat(r)
    w, _, test, pred = data(17)
    r = compare(w, w.y[test], pred, test=test, claim="cross-subject")
    v = get(r, "C1").values
    assert v["p"] is None and v["lo"] is not None and any("sign-flip" in line for line in r.not_checked)


def test_reports_are_reproducible_and_valid_json():
    w, train, test, pred = data(8)
    a, b = (check_predictions(w, pred, train=train, test=test, claim="cross-subject").to_json() for _ in range(2))
    assert a == b
    json.loads(a, parse_constant=lambda c: pytest.fail(f"{c} in JSON"))


def test_pooled_score_and_subject_mean_weight_subjects_differently_and_say_so():
    """One subject with 100 windows, five with 4: the pooled scores and the subject means disagree on the winner."""
    subject = np.repeat(np.arange(8), [4, 4, 100, 4, 4, 4, 4, 4])
    y = np.arange(len(subject)) % 2
    w = Windows.from_columns(y=y, subject=subject, recording=subject)
    test, big = np.flatnonzero(subject > 1), subject[subject > 1] == 2
    a, b = np.where(big, y[test], 0), np.where(big, 0, y[test])  # a is right on the large subject, b on the small ones
    e1 = [get(check_predictions(w, p, train=[0, 1], test=test, claim="cross-subject"), "E1") for p in (a, b)]
    c1 = get(compare(w, a, b, test=test, claim="cross-subject"), "C1")
    assert e1[0].values["score"] == pytest.approx(110 / 120) and e1[1].values["score"] == pytest.approx(70 / 120)
    assert c1.values["difference"] == pytest.approx((0.5 - 5 * 0.5) / 6)
    assert "pooled over 120 windows" in e1[0].message and "every subject counts once" in c1.message


def test_compare_names_subjects_that_lack_a_class():
    w, _, test, pred = data(7)
    keep = np.flatnonzero((w.table["subject"].to_numpy()[test] != 4) | (w.y[test] == 1))
    r = compare(w, w.y[test[keep]], pred[keep], test=test[keep], claim="cross-subject")
    assert "1 of 7 test subjects have no window of some class" in get(r, "C1").message
    ones = test[w.y[test] == 1]  # a class that no test subject has is not a gap of single subjects
    for rows, p in ((test, pred), (ones, w.y[ones])):
        assert "no window of some class" not in str(compare(w, w.y[rows], p, test=rows, claim="cross-subject"))
