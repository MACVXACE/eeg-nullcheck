"""What check_reliance accepts from a PyTorch `predict` (NC-V3-001 M5). Index-coded arrays: bookkeeping only."""

import numpy as np
import pytest
import torch

import eeg_nullcheck as nc

SUBJECT = np.repeat(np.arange(6), 12)
Y = np.tile([0, 0, 1, 1], 18)
WINDOWS = nc.Windows.from_columns(y=torch.tensor(Y), subject=SUBJECT, recording=SUBJECT)
X = np.asfortranarray(np.broadcast_to((2 * Y - 1)[:, None, None], (72, 2, 200)).astype("float32"))


def network():
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(400, 2, bias=False)).eval()
    with torch.no_grad():
        model[1].weight.copy_(torch.stack([-torch.ones(400), torch.ones(400)]))
    return model


def check(predict, x=X):
    return nc.check_reliance(predict, x, WINDOWS, test=np.arange(72), sfreq=100, nuisances=[nc.Channels([0, 1])])


def test_a_tensor_of_labels_is_accepted_and_view_works_on_what_predict_gets():
    model = network()

    def predict(x):
        x = torch.from_numpy(x)
        return model(x.view(len(x), -1)).argmax(dim=1)

    whole, part = check(predict).findings
    assert whole.values["score"] == 1.0 and part.values["share"] == 1.0


def test_logits_are_refused_with_the_fix():
    with pytest.raises(ValueError, match="argmax"), torch.no_grad():
        check(lambda x: network()(torch.from_numpy(x)))


def test_the_dtype_of_x_test_reaches_the_network_unchanged():
    with pytest.raises(RuntimeError, match="dtype"):  # PyTorch's own error: float64 windows are not silently converted
        check(lambda x: network()(torch.from_numpy(x)).argmax(dim=1), X.astype("float64"))


def test_predictions_may_be_a_tensor():
    r = nc.check_predictions(WINDOWS, torch.tensor(Y[24:]), train=np.arange(24), test=np.arange(24, 72),
                             claim="cross-subject", y_true=torch.tensor(Y[24:]))
    assert r.findings[0].values["score"] == 1.0
