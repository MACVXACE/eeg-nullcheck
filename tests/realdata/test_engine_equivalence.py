"""The cached engine (L1/L2) predicts exactly what a plain clone(estimator).fit().predict() predicts,
on real BNCI2014_001 subject 1 (NC-11, NC-25)."""

import numpy as np
import pytest
from sklearn.base import clone

from eeg_nullcheck.core import splits
from eeg_nullcheck.pipelines import make_psd_lr, make_ts_lr
from eeg_nullcheck.probes.engine import Engine

SEED = 20261216


@pytest.mark.parametrize("make", [make_ts_lr, make_psd_lr])
@pytest.mark.parametrize("kind", ["honest", "naive"])
def test_cached_equals_plain(bnci_s1, make, kind, tmp_path):
    ds = bnci_s1
    y = np.asarray(ds.y)
    folds = (splits.honest_split(ds.meta, y, "cross-session", SEED) if kind == "honest"
             else splits.naive_split(ds.meta, y, "per-subject", SEED))
    est = make(SEED)
    for cache_dir in (None, tmp_path):  # second pass: disk L1 cache written then read
        for _ in range(2 if cache_dir else 1):
            eng = Engine(SEED, cache_dir=cache_dir)
            feats, tail = eng.prepare(ds.eeg, est, folds, "t")
            got = eng.predict(feats, tail, y, ds.n_epochs, "t")
            for f in folds:
                plain = clone(est).fit(ds.eeg[f.train], y[f.train]).predict(ds.eeg[f.test])
                assert np.array_equal(got.pred[f.test].astype(str), np.asarray(plain).astype(str)), f.name
