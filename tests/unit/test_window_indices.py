"""Sample-index arithmetic of from_epochs windows (pure integer math; no signal)."""

import pytest

from eeg_nullcheck.builders.epochs import window_indices
from eeg_nullcheck.errors import ContainerInvalid


def test_task_and_pre_windows_of_cue_anchored_epochs():
    # epochs tmin=-1.5 s, tmax=2.5 s at 250 Hz -> 1001 samples
    assert window_indices(-1.5, 250.0, 1001, (0.5, 2.5)) == (500, 500)
    assert window_indices(-1.5, 250.0, 1001, (-1.5, -0.2)) == (0, 325)
    assert window_indices(-1.5, 1000.0, 4001, (-1.5, -0.2)) == (0, 1300)


def test_default_window_starts_at_max_tmin_zero():
    assert window_indices(-1.5, 250.0, 1001, None) == (375, 626)
    assert window_indices(0.5, 250.0, 500, None) == (0, 500)


@pytest.mark.parametrize("window", [(2.0, 3.0), (-2.0, 0.0), (1.0, 1.0), (1.0, 0.5)])
def test_window_outside_or_empty_raises(window):
    with pytest.raises(ContainerInvalid):
        window_indices(-1.5, 250.0, 1001, window)
