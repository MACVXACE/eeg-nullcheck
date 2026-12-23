"""Windows and check_split on real recordings (NC-V3-001 M1 gate). Reads provenance and samples; fits nothing."""

import mne
import numpy as np
import pandas as pd
import pytest
from moabb.datasets import BNCI2014_001

import eeg_nullcheck as nc
from eeg_nullcheck.builders._common import call_offline
from eeg_nullcheck.builders.moabb import _events
from eeg_nullcheck.core.splits import honest_split, naive_split


def as_split(fold):
    return {"train": fold.train, "test": fold.test}


def brute_force(w, train, test):
    """Every (test, train) pair in one recording that shares at least one sample."""
    t = w.table
    a, b = t.iloc[test], t.iloc[train]
    hit = ((a["recording"].to_numpy()[:, None] == b["recording"].to_numpy()[None])
           & (a["start"].to_numpy()[:, None] < b["stop"].to_numpy()[None])
           & (b["start"].to_numpy()[None] < a["stop"].to_numpy()[:, None]))
    return {(int(test[i]), int(train[j])) for i, j in zip(*np.nonzero(hit), strict=True)}


@pytest.fixture(scope="module")
def sliding(bnci_s1):
    """Overlapping windows of two lengths inside every real imagery period of D-B subject 1."""
    m = bnci_s1.meta
    parts = [pd.DataFrame({"y": np.asarray(bnci_s1.y), "subject": m["subject"], "session": m["session"],
                           "run": m["run"], "recording": m["session"] + "/" + m["run"],
                           "start": m["cue_sample"] + off, "stop": m["cue_sample"] + off + length})
             for off, length in ((0, 500), (125, 500), (250, 500), (375, 250), (500, 500))]
    return nc.Windows.from_columns(**pd.concat(parts).to_dict("series"), sfreq=250.0)


def test_overlap_equals_brute_force_on_shuffled_real_windows(sliding):
    n = len(sliding)
    order = np.random.default_rng(0).permutation(n)
    for k in range(5):
        test = order[k::5]
        train = np.setdiff1d(order, test)
        want = brute_force(sliding, train, test)
        [f] = [f for f in nc.check_split(sliding, {"train": train, "test": test}, claim="within-session").findings
               if f.code == "S1"]
        assert {t for t, _ in f.rows} == {t for t, _ in want} != set()
        assert set(f.rows) <= want


def test_blocking_by_run_removes_every_overlap(sliding):
    last = (sliding.table["run"] == sliding.table["run"].max()).to_numpy()
    assert brute_force(sliding, np.flatnonzero(~last), np.flatnonzero(last)) == set()
    nc.check_split(sliding, {"train": ~last, "test": last}, claim="cross-run").raise_for_errors()


def test_two_real_runs_with_the_same_sample_numbers_do_not_overlap(sliding):
    t = sliding.table
    first, second = sorted(t["recording"].unique())[:2]
    a, b = t[t["recording"] == first], t[t["recording"] == second]
    assert a["start"].min() < b["stop"].max() and b["start"].min() < a["stop"].max()  # the number ranges do meet
    r = nc.check_split(sliding, {"train": a.index.to_numpy(), "test": b.index.to_numpy()}, claim="within-session")
    assert r.errors == ()


def test_locked_splits_on_real_metadata(bnci_s1, ds004504_subset):
    """v2's honest splits satisfy their claims and its naive splits break them, as judged by check_split."""
    m = bnci_s1.meta
    w = nc.Windows.from_columns(y=bnci_s1.y, subject=m["subject"], session=m["session"], run=m["run"],
                                recording=m["session"] + "/" + m["run"], start=m["cue_sample"],
                                stop=m["cue_sample"] + 500)
    nc.check_split(w, [as_split(f) for f in honest_split(m, bnci_s1.y, "cross-session", 0)],
                   claim="cross-session").raise_for_errors()

    m = ds004504_subset.meta
    w = nc.Windows.from_columns(y=ds004504_subset.y, subject=m["subject"], recording=m["subject"])
    honest = nc.check_split(w, [as_split(f) for f in honest_split(m, ds004504_subset.y, "cross-subject", 0)],
                            claim="cross-subject")
    honest.raise_for_errors()
    folds = naive_split(m, ds004504_subset.y, "pooled", 0)
    naive = nc.check_split(w, [as_split(f) for f in folds], claim="cross-subject")
    assert {f.fold for f in naive.errors if f.code == "S2"} == set(range(len(folds)))


# ------------------------------------------------------------------------------------------------------ MNE adapter
@pytest.fixture(scope="module")
def raws(bnci_s1):  # bnci_s1 first: its manifest check covers the files read here
    ds = BNCI2014_001()
    tree = call_offline(lambda: ds.get_data([1]), "BNCI2014_001 subject 1")[1]
    return {f"{s}/{r}": tree[s][r] for s in sorted(tree) for r in sorted(tree[s])[:2]}


@pytest.mark.parametrize("decim", [1, 5])
def test_from_mne_positions_address_the_samples_the_epochs_hold(raws, decim):
    code = BNCI2014_001().event_id.values()
    parts = []
    for name, raw in raws.items():
        ev = _events(raw, list(code))
        md = pd.DataFrame({"subject": 1, "file": name, "session": name.split("/")[0]}, index=range(len(ev)))
        ep = mne.Epochs(raw, ev, tmin=0.5, tmax=2.5, baseline=None, preload=True, metadata=md, decim=decim,
                        verbose="ERROR")
        w = nc.Windows.from_mne(ep, recording="file", subject="subject")
        assert list(w.y) == list(ev[:, 2]) and w.sfreq == 250.0
        assert "session" in w.table and "run" not in w.table
        picks, data = mne.pick_types(raw.info, eeg=True, eog=True), ep.get_data()
        for (_, row), held in zip(w.table.iterrows(), data, strict=True):
            seg = raw.get_data(start=row["start"] - raw.first_samp, stop=row["stop"] - raw.first_samp)
            assert np.array_equal(seg[picks][:, ::decim], held[mne.pick_types(ep.info, eeg=True, eog=True)])
        parts.append((ep, w))

    # concatenate_epochs shifts events per object: spacing inside a recording, which S1 and S4 use, must survive
    joined = nc.Windows.from_mne(mne.concatenate_epochs([ep for ep, _ in parts], verbose="ERROR"), recording="file")
    alone = pd.concat([w.table for _, w in parts], ignore_index=True)
    for name, rows in joined.table.groupby("recording"):
        shift = rows["start"] - alone.loc[rows.index, "start"]
        assert shift.nunique() == 1, name
        assert (rows["stop"] - rows["start"]).equals((alone["stop"] - alone["start"]).loc[rows.index])
