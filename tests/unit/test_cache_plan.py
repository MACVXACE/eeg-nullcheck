"""Caching contract: exact-type whitelists (NC-11, NC-25)."""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eeg_nullcheck.pipelines import EpochBandpass, LogPSD, cache_plan, make_psd_lr, make_ts_lr


def names(steps):
    return [type(s).__name__ for s in steps]


def test_builtin_plans():
    pre, uns, tail = cache_plan(make_ts_lr(0))
    assert names(pre) == ["EpochBandpass", "Covariances"]
    assert names(uns) == ["TangentSpace", "StandardScaler"]
    assert names(tail) == ["LogisticRegression"]
    pre, uns, tail = cache_plan(make_psd_lr(0))
    assert names(pre) == ["EpochBandpass", "LogPSD"] and names(uns) == ["StandardScaler"]


def test_subclass_is_never_cached():
    class MyScaler(StandardScaler):
        pass

    pre, uns, tail = cache_plan(make_pipeline(LogPSD(), MyScaler(), LogisticRegression()))
    assert names(pre) == ["LogPSD"] and uns == [] and names(tail) == ["MyScaler", "LogisticRegression"]


def test_non_pipeline_and_last_step_kept():
    lr = LogisticRegression()
    assert cache_plan(lr) == ([], [], [lr])
    pre, uns, tail = cache_plan(make_pipeline(EpochBandpass(), StandardScaler()))
    assert names(pre) == ["EpochBandpass"] and uns == [] and names(tail) == ["StandardScaler"]
