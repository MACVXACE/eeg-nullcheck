"""check_predictions and compare: what do finished predictions support? (docs/V3_ARCHITECTURE.md §3.3)

Nothing is retrained. The score is balanced accuracy. Subjects, never windows, are the sampling unit. With fewer than
six test subjects there is no interval and no p-value: 2 / 2**6 is the first exact two-sided sign-flip p below 0.05.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from eeg_nullcheck.core.stats import make_rng, subject_bootstrap
from eeg_nullcheck.errors import WindowsInvalid
from eeg_nullcheck.findings import Finding, Report
from eeg_nullcheck.floor import DESCRIPTION, floor_predictions
from eeg_nullcheck.probes.scoring import CountTable, count_table, per_subject_scores, score
from eeg_nullcheck.split import CLAIMS, _indices, check_split
from eeg_nullcheck.windows import Windows

Array = np.ndarray[Any, Any]
MIN_SUBJECTS = 6
MAX_EXACT = 16
RESAMPLES = 2000
ARGMAX = "Turn logits or probabilities into labels first, e.g. classes[scores.argmax(axis=1)]"


def check_predictions(windows: Windows, y_pred: Any, *, train: Any, test: Any, claim: str,
                      y_true: Any = None) -> Report:
    """Score predictions, compare them with no-EEG floors on the same split, and check the split itself.

    `y_pred` holds one class label per test window, in the order of `test`. For cross-validation pass lists of folds
    for `y_pred`, `train` and `test`; the folds are pooled. Pass `y_true`, the labels your evaluation loop saw, to
    verify that the order is right.

    The score pools all test windows, so a subject with more windows counts more. `compare` counts every subject once:
    its difference can differ from the difference of two pooled scores, even in sign.
    """
    tests = _folds(test)
    trains = _folds(train, len(tests), "train")
    folds = [{"train": a, "test": b} for a, b in zip(trains, tests, strict=True)]
    split = check_split(windows, folds if _is_folds(test) else folds[0], claim=claim)
    rows = [_indices(fold, len(windows)) for fold in folds]
    order = np.concatenate([r["test"] for r in rows])
    not_checked = [*split.not_checked, *_check_order(windows, y_true, test, order)]
    model = _counts(windows, _labels(windows, y_pred, rows, "y_pred"), order)
    n = len(model.subjects)

    value = score(model, "pooled")
    lo, hi = _interval(lambda r: score(model, "pooled", r), n)
    per = _per_subject(windows, model)
    detail = "" if n >= MIN_SUBJECTS else ". Per subject: " + ", ".join(f"{k}: {v:.3f}" for k, v in per.items())
    findings = [*split.findings, Finding(
        "E1", "info",
        f"balanced accuracy {value:.3f}{_range(lo, hi)}, pooled over {len(order)} windows from {_subjects(n)}{detail}",
        values={"score": value, "lo": lo, "hi": hi, "per_subject": per})]
    gaps = _class_gaps(windows, rows, order)
    if gaps:
        findings.append(Finding("E2", "info", "; ".join(gaps)))

    table = windows.table.drop(columns="y")
    fitted = [floor_predictions(table, windows.y[r["train"]], r["train"], r["test"]) for r in rows]
    for code, name in (("F1", "group"), ("F2", "position"), ("F3", "neighbour")):
        if name not in fitted[0]:
            continue
        floor = _counts(windows, np.concatenate([f[name][0] for f in fitted]), order)
        known = float(np.concatenate([f[name][1] for f in fitted]).mean())
        findings.append(_floor_finding(code, name, model, floor, known))
    if "start" not in table:
        not_checked.append("position and neighbour floors: no start and stop columns")
    return Report(claim, tuple(findings), (*not_checked, *_too_few(n)))


def compare(windows: Windows, y_pred_a: Any, y_pred_b: Any, *, test: Any, claim: str, y_true: Any = None) -> Report:
    """Is model A better than model B on the same test windows? Positive differences favour A.

    The estimate is the mean over test subjects of the difference in balanced accuracy, so every person counts once.
    The p-value flips the sign of each subject's difference in every possible way (6 to 16 subjects).
    """
    if claim not in CLAIMS:
        raise ValueError(f"unknown claim {claim!r}; use one of {list(CLAIMS)}")
    rows = [_indices({"train": [0], "test": t}, len(windows)) for t in _folds(test)]
    order = np.concatenate([r["test"] for r in rows])
    a, b = (_counts(windows, _labels(windows, p, rows, name), order)
            for p, name in ((y_pred_a, "y_pred_a"), (y_pred_b, "y_pred_b")))
    scores_a, scores_b = _per_subject(windows, a), _per_subject(windows, b)
    diff = np.array([scores_a[s] - scores_b[s] for s in scores_a])
    n = len(diff)
    lo, hi = _interval(lambda r: float(diff[r].mean()), n)
    p = sign_flip_p(diff) if MIN_SUBJECTS <= n <= MAX_EXACT else None
    per = dict(zip(scores_a, diff.tolist(), strict=True))
    detail = "" if p is None else f", exact sign-flip p = {p:.3g}"
    if n < MIN_SUBJECTS:
        detail = ". Per subject: " + ", ".join(f"{k}: {v:+.3f}" for k, v in per.items())
    partial = int((a.total[:, a.total.sum(axis=0) > 0] == 0).any(axis=1).sum())
    if partial:
        detail += (f". {partial} of {_subjects(n)} have no window of some class; their score covers only the classes "
                   "they have")
    finding = Finding("C1", "info", f"A minus B: {diff.mean():+.3f}{_range(lo, hi, '+')} in mean per-subject balanced "
                      f"accuracy (every subject counts once), {_subjects(n)}{detail}",
                      values={"difference": float(diff.mean()), "lo": lo, "hi": hi, "p": p, "per_subject": per})
    not_checked = ["the split: compare() reads test rows only; use check_split or check_predictions",
                   *_check_order(windows, y_true, test, order), *_too_few(n)]
    if n > MAX_EXACT:
        not_checked.append(f"exact sign-flip p: computed for up to {MAX_EXACT} subjects")
    return Report(claim, (finding,), tuple(not_checked))


def sign_flip_p(diff: Array) -> float:
    """Exact two-sided p: the share of all 2**n sign patterns whose absolute sum reaches the observed one."""
    n = len(diff)
    signs = 1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
    return float(np.mean(np.abs(signs @ diff) >= abs(diff.sum()) - 1e-12))  # 1e-12: rounding must not break ties


def _class_gaps(windows: Windows, rows: list[dict[str, Any]], order: Array) -> list[str]:
    """What makes a balanced accuracy easy to misread: classes missing from the test or the training windows."""
    out = []
    classes, present = np.unique(windows.y), np.unique(windows.y[order])
    if len(present) < len(classes):
        out.append(f"only {len(present)} of {len(classes)} classes occur in the test windows, so always answering with "
                   f"one of them scores {1 / len(present):.3f}")
    for k, r in enumerate(rows):
        unseen = np.setdiff1d(windows.y[r["test"]], windows.y[r["train"]])
        if len(unseen):
            fold = f" in fold {k}" if len(rows) > 1 else ""
            names = ", ".join(map(str, unseen))
            out.append(f"test windows of class {names}{fold} have no training window of that class")
    return out


def _floor_finding(code: str, name: str, model: CountTable, floor: CountTable, known: float) -> Finding:
    value = score(floor, "pooled")
    difference = score(model, "pooled") - value
    lo, hi = _interval(lambda r: score(model, "pooled", r) - score(floor, "pooled", r), len(model.subjects))
    scope = "" if name == "position" else f"; applies to {known:.0%} of test windows"
    return Finding(code, "info", f"{name} floor: this split lets a model reach {value:.3f} without EEG "
                   f"({DESCRIPTION[name]}{scope}). Score minus floor: {difference:+.3f}{_range(lo, hi, '+')}",
                   values={"floor": value, "known": known, "difference": difference, "lo": lo, "hi": hi})


def _interval(stat: Callable[[Array], float], n: int) -> tuple[float | None, float | None]:
    """95% percentile bootstrap over subjects. Every call draws the same resamples."""
    if n < MIN_SUBJECTS:
        return None, None
    lo, hi, _ = subject_bootstrap(stat, np.arange(n), make_rng(0, "v3", "subjects"), RESAMPLES)
    return lo, hi


def _counts(windows: Windows, labels: Array, order: Array) -> CountTable:
    """Per-subject counts over the tested rows. Subjects are codes into `_names`."""
    codes = windows.table["subject"].factorize()[0]
    return count_table(windows.y[order], labels, np.ones(len(order), dtype=bool), codes[order],
                       np.unique(windows.y).tolist())


def _per_subject(windows: Windows, table: CountTable) -> dict[str, float]:
    names = windows.table["subject"].factorize()[1]
    return {str(names[int(code)]): value for code, value in per_subject_scores(table).items()}


def _labels(windows: Windows, given: Any, rows: list[dict[str, Any]], name: str) -> Array:
    """The predictions of all folds as one array, checked against the test rows and the known classes."""
    classes = np.unique(windows.y)
    if classes.dtype.kind == "f" and (classes != np.floor(classes)).any():
        raise WindowsInvalid("y holds continuous values; predictions are scored as class labels")
    folds = [np.asarray(p) for p in (_folds(given, len(rows), name) if len(rows) > 1 or _is_folds(given) else [given])]
    for p, r in zip(folds, rows, strict=True):
        if p.ndim != 1:
            raise WindowsInvalid(f"{name} must hold one label per test window, got shape {p.shape}. {ARGMAX}")
        if len(p) != len(r["test"]):
            raise WindowsInvalid(f"{name} has {len(p)} predictions for {len(r['test'])} test windows")
        unknown = set(p.tolist()) - set(classes.tolist())
        if unknown:
            raise WindowsInvalid(f"{name} has labels that are not in y: {sorted(unknown, key=str)[:5]}; "
                                 f"y has {classes.tolist()[:10]}")
    return np.concatenate(folds)


def _check_order(windows: Windows, y_true: Any, test: Any, order: Array) -> list[str]:
    if y_true is None:
        return ["the order of the predictions: pass y_true, the labels your evaluation loop saw, to verify it"]
    seen = np.concatenate([np.asarray(y) for y in _folds(y_true, len(_folds(test)), "y_true")])
    if seen.tolist() != windows.y[order].tolist():
        raise WindowsInvalid("y_true differs from the labels of the test rows: the predictions are in a different "
                             "order (a shuffling DataLoader?) or belong to other windows")
    return []


def _too_few(n: int) -> list[str]:
    if n >= MIN_SUBJECTS:
        return []
    return [f"intervals and p-values: {_subjects(n)} cannot support a population claim "
            f"(at least {MIN_SUBJECTS} are needed)"]


def _is_folds(value: Any) -> bool:
    return isinstance(value, list | tuple) and len(value) > 0 and np.ndim(value[0]) > 0


def _folds(value: Any, n: int | None = None, name: str = "test") -> Sequence[Any]:
    folds = value if _is_folds(value) else [value]
    if n is not None and len(folds) != n:
        raise WindowsInvalid(f"{n} test fold{'s' if n != 1 else ''} but {len(folds)} for {name}. A list of arrays is "
                             "read as one array per fold; join the batches of one fold with np.concatenate")
    return folds


def _range(lo: float | None, hi: float | None, sign: str = "") -> str:
    return "" if lo is None or hi is None else f" [{lo:{sign}.3f}, {hi:{sign}.3f}]"


def _subjects(n: int) -> str:
    return f"{n} test subject{'s' if n != 1 else ''}"
