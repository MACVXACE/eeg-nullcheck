"""No-EEG floors: what a rule that only knows where a window came from predicts on the same split
(docs/V3_ARCHITECTURE.md §3.3).

Every rule is fitted on training rows and training labels. The window table is passed without its labels, so a floor
cannot see a test label.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

Array = np.ndarray[Any, Any]
DESCRIPTION = {
    "group": "the most common training label of the window's recording, else of its subject",
    "position": "a depth-3 tree on the time since the first window of the recording",
    "neighbour": "the label of the nearest training window in the same recording",
}


def floor_predictions(table: pd.DataFrame, y_train: Array, train: Array, test: Array) -> dict[str, tuple[Array, Array]]:
    """For each floor: a label per test row, and whether the rule knew that row's group.

    Rows it does not know get the most common training label. `position` and `neighbour` need start and stop.
    """
    if "y" in table:
        raise ValueError("pass the window table without its labels")
    common = _most_common(y_train)
    out = {"group": _group(table, y_train, train, test, common)}
    if "start" in table:
        out["position"] = _position(table, y_train, train, test)
        out["neighbour"] = _neighbour(table, y_train, train, test, common)
    return out


def _most_common(labels: Array) -> Any:
    values, counts = np.unique(labels, return_counts=True)
    return values[counts.argmax()]


def _group(table: pd.DataFrame, y_train: Array, train: Array, test: Array, common: Any) -> tuple[Array, Array]:
    labels, known = np.full(len(test), common), np.zeros(len(test), dtype=bool)
    for column in ("subject", "recording"):  # the recording is the finer group, so it has the last word
        group = table[column].factorize()[0]
        order = np.argsort(group[train], kind="stable")
        names, first = np.unique(group[train][order], return_index=True)
        majority = np.array([_most_common(part) for part in np.split(y_train[order], first[1:])])
        at = np.minimum(np.searchsorted(names, group[test]), len(names) - 1)
        seen = names[at] == group[test]
        labels[seen], known = majority[at[seen]], known | seen
    return labels, known


def _position(table: pd.DataFrame, y_train: Array, train: Array, test: Array) -> tuple[Array, Array]:
    time = (table["start"] - table.groupby("recording")["start"].transform("min")).to_numpy()[:, None]
    # balanced, because the score is balanced accuracy
    tree = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=0).fit(time[train], y_train)
    return tree.predict(time[test]), np.ones(len(test), dtype=bool)


def _neighbour(table: pd.DataFrame, y_train: Array, train: Array, test: Array, common: Any) -> tuple[Array, Array]:
    labels, known = np.full(len(test), common), np.zeros(len(test), dtype=bool)
    recording = table["recording"].factorize()[0]
    centre = (table["start"] + table["stop"]).to_numpy()  # twice the centre: stays an integer
    order = np.lexsort((centre[train], recording[train]))
    recs, first = np.unique(recording[train][order], return_index=True)
    ends = np.append(first[1:], len(order))
    by_test = np.argsort(recording[test], kind="stable")
    for rec, a, b in zip(recs, first, ends, strict=True):
        rows = by_test[slice(*np.searchsorted(recording[test][by_test], [rec, rec + 1]))]
        near, at = centre[train][order[a:b]], centre[test[rows]]
        right = np.searchsorted(near, at).clip(0, len(near) - 1)
        left = (right - 1).clip(0)
        best = np.where(np.abs(at - near[left]) <= np.abs(near[right] - at), left, right)
        labels[rows], known[rows] = y_train[order[a:b]][best], True
    return labels, known
