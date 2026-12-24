"""NullCheck v3 on real braindecode networks: train two, then run all four checks.

Needs PyTorch: pip install "eeg-nullcheck[v2]" braindecode skorch
Download the data first (python scripts/download.py --datasets BNCI2014_001). This example never downloads.

    python examples/braindecode_audit.py

Both networks learn four-class motor imagery on subjects 1-3 and are tested on the second session of subjects 4-9,
whom they never saw. The short training shows how the calls fit together; it is not a benchmark of either network.

Look at the position floor (F2) in the output. Most subjects of this dataset saw the same cues in the same order at the
same times, so trial time alone predicts some labels of a new subject. A subject split does not remove that.
"""

from __future__ import annotations

import numpy as np
import torch
from braindecode import EEGClassifier
from braindecode.datasets import BaseConcatDataset, RawDataset
from braindecode.models import EEGNet, ShallowFBCSPNet
from braindecode.preprocessing import create_windows_from_events
from moabb.datasets import BNCI2014_001
from torch.utils.data import Subset

import eeg_nullcheck as nc
from eeg_nullcheck.builders._common import call_offline  # blocks the network: never downloads

SFREQ = 250
CLASSES = {"feet": 0, "left_hand": 1, "right_hand": 2, "tongue": 3}


def load(subjects: list[int]) -> BaseConcatDataset:
    """The 4 s after each cue, 22 EEG channels in microvolts, from the unfiltered MOABB recordings."""
    source = BNCI2014_001()
    recordings = []
    for subject in subjects:
        tree = call_offline(lambda s=subject: source.get_data([s]), f"BNCI2014_001 subject {subject}")[subject]
        for session in sorted(tree):
            for run in sorted(tree[session]):
                raw = tree[session][run].pick("eeg").apply_function(lambda x: x * 1e6, channel_wise=False)
                recordings.append(RawDataset(raw, {"subject": subject, "session": session, "run": run}))
    # MOABB's annotations start at the cue and last 4 s, so the windows need no offset
    return create_windows_from_events(BaseConcatDataset(recordings), mapping=CLASSES, preload=True)


def train(network: type[torch.nn.Module], data: Subset, epochs: int) -> EEGClassifier:
    torch.manual_seed(0)
    model = network(n_chans=22, n_outputs=len(CLASSES), n_times=4 * SFREQ, sfreq=SFREQ)
    learner = EEGClassifier(model, optimizer=torch.optim.AdamW, optimizer__lr=1e-3, batch_size=64, max_epochs=epochs,
                            train_split=None, iterator_train__shuffle=True, classes=list(CLASSES.values()), verbose=0)
    return learner.fit(data, y=None)


def main(epochs: int = 30) -> list[nc.Report]:
    dataset = load(list(range(1, 10)))
    windows = nc.Windows.from_braindecode(dataset, sfreq=SFREQ)
    subject, session = windows.table["subject"].to_numpy(), windows.table["session"].to_numpy()
    split = {"train": np.flatnonzero(subject <= 3), "test": np.flatnonzero((subject > 3) & (session == "1test"))}

    # 1. Before training: is the split what the claim says?
    reports = [nc.check_split(windows, split, claim="cross-subject")]
    reports[0].raise_for_errors()

    fitting, test = Subset(dataset, split["train"].tolist()), Subset(dataset, split["test"].tolist())
    shallow, eegnet = (train(network, fitting, epochs) for network in (ShallowFBCSPNet, EEGNet))
    y_true = np.array([test[i][1] for i in range(len(test))])  # the labels as the network's data loader gives them
    predicted = shallow.predict(test)

    # 2. Is the score above what a model without EEG gets, and how certain is it?
    reports.append(nc.check_predictions(windows, predicted, **split, claim="cross-subject", y_true=y_true))
    # 3. Is one network better than the other?
    reports.append(nc.compare(windows, predicted, eegnet.predict(test), test=split["test"], claim="cross-subject",
                              y_true=y_true))
    # 4. Which parts of the signal does it need? skorch's predict() puts the network in evaluation mode.
    x_test = np.stack([test[i][0] for i in range(len(test))])
    reports.append(nc.check_reliance(shallow.predict, x_test, windows, test=split["test"], sfreq=SFREQ,
                                     nuisances=[nc.Band(8, 30), nc.Band(55, 95)]))
    for report in reports:
        print(report, end="\n\n")
    return reports


if __name__ == "__main__":
    main()
