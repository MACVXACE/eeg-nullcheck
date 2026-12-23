"""Windows.from_braindecode on a real braindecode dataset (NC-V3-001 M1). Needs torch, so it runs outside `.venv`:

    .venv-torch/bin/python -m pytest -q tests_torch
"""

import numpy as np
import pytest
from braindecode.datasets import BaseConcatDataset, RawDataset
from braindecode.preprocessing import create_windows_from_events
from moabb.datasets import BNCI2014_001
from torch.utils.data import Subset

import eeg_nullcheck as nc
from eeg_nullcheck.builders._common import call_offline
from eeg_nullcheck.errors import WindowsInvalid


@pytest.fixture(scope="module")
def dataset():
    """Two real runs of each session of subject 1, cut into 2 s windows with a 0.5 s stride."""
    tree = call_offline(lambda: BNCI2014_001().get_data([1]), "BNCI2014_001 subject 1")[1]
    recordings = [RawDataset(tree[s][r], {"subject": 1, "session": s, "run": r})
                  for s in sorted(tree) for r in sorted(tree[s])[:2]]
    return create_windows_from_events(BaseConcatDataset(recordings), window_size_samples=500,
                                      window_stride_samples=125, preload=True)


def test_positions_address_the_samples_the_network_sees(dataset):
    w = nc.Windows.from_braindecode(dataset)
    assert len(w) == len(dataset) and w.table["recording"].nunique() == 4
    for i in range(0, len(w), 37):
        x, y, _ = dataset[i]
        row = w.table.iloc[i]
        raw = dataset.datasets[row["recording"]].raw
        assert np.array_equal(raw.get_data(start=row["start"], stop=row["stop"]).astype("float32"), np.asarray(x))
        assert y == row["y"]


def test_a_shuffled_subset_split_is_caught_and_a_session_split_is_not(dataset):
    w = nc.Windows.from_braindecode(dataset)
    even, odd = Subset(dataset, range(0, len(dataset), 2)), Subset(dataset, range(1, len(dataset), 2))
    r = nc.check_split(w, {"train": even.indices, "test": odd.indices}, claim="within-session")
    [f] = [f for f in r.errors if f.code == "S1"]
    t, o = f.rows[0]
    a, b = w.table.iloc[t], w.table.iloc[o]
    shared = min(a["stop"], b["stop"]) - max(a["start"], b["start"])
    first, second = (dataset[t][0], dataset[o][0]) if a["start"] < b["start"] else (dataset[o][0], dataset[t][0])
    assert shared > 0 and np.array_equal(np.asarray(first)[:, -shared:], np.asarray(second)[:, :shared])

    session = w.table["session"].to_numpy()
    nc.check_split(w, {"train": session == session[0], "test": session != session[0]},
                   claim="cross-session").raise_for_errors()


def test_a_subset_is_refused_with_the_fix(dataset):
    with pytest.raises(WindowsInvalid, match=r"full dataset.*indices"):
        nc.Windows.from_braindecode(Subset(dataset, [0, 1]))
