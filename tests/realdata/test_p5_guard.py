"""SPEC §3.3 item 4 / sanity gate S4: every P5 sample index is < cue - round(0.2 * sfreq_native)."""

import numpy as np
import pytest

from eeg_nullcheck.config import locked


@pytest.mark.parametrize("fixture", ["bnci_s1", "lee_s1"])
def test_pre_window_never_reaches_guard(fixture, request):
    ds = request.getfixturevalue(fixture)
    m = ds.meta
    guard = m["guard_samples"].to_numpy()
    last_used = m["pre_stop_sample"].to_numpy() - 1
    assert np.all(last_used < m["cue_sample"].to_numpy() - guard + 0)  # strict: last index < cue - guard
    assert np.all(m["pre_stop_sample"].to_numpy() <= m["cue_sample"].to_numpy() - guard)
    sf = m["sfreq_native"].to_numpy()
    pw0, pw1 = locked()["signal"]["pre_window_s"]
    np.testing.assert_array_equal(m["pre_stop_sample"] - m["pre_start_sample"], np.round((pw1 - pw0) * sf))


@pytest.mark.parametrize("fixture", ["bnci_s1", "lee_s1"])
def test_pre_window_shape_validity_and_nan_policy(fixture, request):
    ds = request.getfixturevalue(fixture)
    assert ds.eeg_pre is not None and ds.pre_valid is not None
    assert ds.eeg_pre.shape[2] == 325
    assert ds.pre_valid.mean() >= locked()["signal"]["pre_valid_min_fraction"]
    assert np.all(np.isfinite(ds.eeg_pre[ds.pre_valid]))
    assert np.all(np.isnan(ds.eeg_pre[~ds.pre_valid]))
