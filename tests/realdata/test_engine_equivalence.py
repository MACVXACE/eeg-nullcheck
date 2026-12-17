"""The cached engine (L1/L2) predicts exactly what a plain clone(estimator).fit().predict() predicts,
on real BNCI2014_001 subject 1 (NC-11, NC-25); chunked L1 and buffer alignment never change a value."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import eeg_nullcheck.probes.audit as au
from eeg_nullcheck.config import locked
from eeg_nullcheck.core import splits
from eeg_nullcheck.dsp import line_exclusions
from eeg_nullcheck.pipelines import LogPSD, cache_plan, make_lr, make_psd_lr, make_ts_lr
from eeg_nullcheck.probes.engine import L1_CHUNK, PAGE_ALIGN, Engine, _perm_one, aligned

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


def _p6_eeg_high(ds):
    lo, hi = locked()["p6"]["eeg_high_band_hz"]
    return make_pipeline(LogPSD(float(lo), float(hi), tuple(line_exclusions(ds.line_freq))), StandardScaler(),
                         make_lr(SEED))


def test_l1_chunked_equals_whole_array(bnci_all, tmp_path):
    """Chunked L1 (RAM, disk write, disk read via memmap) is bit-identical to one whole-array call."""
    ds = bnci_all
    assert ds.n_epochs > L1_CHUNK  # more than one chunk, last one partial
    cases = [(ds.eeg, make_ts_lr(SEED)), (ds.eeg, make_psd_lr(SEED)), (ds.eeg, _p6_eeg_high(ds)),
             (ds.aux["eog"], _p6_eeg_high(ds))]
    for X, est in cases:
        prefix = cache_plan(est)[0]
        whole = X
        for step in prefix:
            whole = clone(step).transform(whole)
        for eng in (Engine(SEED), Engine(SEED, cache_dir=tmp_path), Engine(SEED, cache_dir=tmp_path)):
            got = eng.l1(X, prefix)
            assert np.array_equal(np.asarray(got), np.asarray(whole)), [type(s).__name__ for s in prefix]


def test_tail_fit_ignores_buffer_alignment(bnci_s1):
    """Blocker found at Gate 2: Accelerate's lbfgs result depended on the input address (joblib memmaps are
    16-byte aligned), so P6/eeg_high perm 81 differed between n_jobs=1 and loky. Fits must see page-aligned
    inputs wherever the arrays live."""
    ds = bnci_s1
    ctx, _ = au.build_context(ds)
    feats, tail = ctx.engine.prepare(ds.eeg, _p6_eeg_high(ds), ctx.user_folds, "P6/eeg_high")

    def shifted(a, off):  # same values, data starting `off` bytes past a page boundary
        buf = np.empty(a.nbytes + 2 * PAGE_ALIGN, dtype=np.uint8)
        start = (-buf.ctypes.data) % PAGE_ALIGN + off
        v = buf[start:start + a.nbytes].view(a.dtype).reshape(a.shape)
        v[...] = a
        return v

    tr_idx, te_idx = [f.fold.train for f in feats], [f.fold.test for f in feats]
    for off in (16, 48, 128):
        moved = [shifted(f.train, off) for f in feats]
        assert all(aligned(m).ctypes.data % PAGE_ALIGN == 0 and np.array_equal(aligned(m), m) for m in moved)
        for k in (0, 81):
            args = (k, ctx.seed, "P6/eeg_high", ctx.permuter(), ctx.scorer(), tail)
            ref = _perm_one(*args, [f.train for f in feats], [f.test for f in feats], tr_idx, te_idx, ds.n_epochs)
            got = _perm_one(*args, moved, [shifted(f.test, off) for f in feats], tr_idx, te_idx, ds.n_epochs)
            assert got == ref, (off, k)
