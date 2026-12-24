"""The PyTorch snippet of README.md, as printed, on a network trained on real BNCI2014_001 recordings (NC-V3-001 M5)."""

import re
import sys
from pathlib import Path

import numpy as np
from braindecode.models import ShallowFBCSPNet
from torch.utils.data import Subset

import eeg_nullcheck as nc

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "examples"))
import braindecode_audit  # noqa: E402


def test_the_pytorch_snippet_runs_as_printed(capsys):
    [code] = [c for c in re.findall(r"```python\n(.*?)```", (REPO / "README.md").read_text(), re.S) if "torch" in c]
    dataset = braindecode_audit.load([1])
    w = nc.Windows.from_braindecode(dataset)
    session = w.table["session"].to_numpy()
    train, test = np.flatnonzero(session == "0train"), np.flatnonzero(session == "1test")
    learner = braindecode_audit.train(ShallowFBCSPNet, Subset(dataset, train.tolist()), epochs=30)
    names = {"nc": nc, "w": w, "test": test, "model": learner.module_.cpu(),
             "X_test": np.stack([dataset[int(i)][0] for i in test]), "ch_names": dataset.datasets[0].raw.ch_names}
    exec(code, names)
    printed = capsys.readouterr().out
    assert "W1 info" in printed and "8-30 Hz swapped" in printed and "channels Fz swapped" in printed
