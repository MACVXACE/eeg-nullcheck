"""NullCheck v3 on an OpenEEGBench experiment: audit the very model and predictions that `Experiment.run()` scored.

Needs PyTorch: pip install "eeg-nullcheck[v2]" open-eeg-bench==0.6.0
Download the data first (python scripts/download.py --datasets BNCI2014_001). This example never downloads.

    python examples/openeegbench_audit.py

`run()` returns the score but not the predictions, so `KeepLearner` holds on to the trained learner. Everything else is
OpenEEGBench's own code: its bcic2a split (train on subjects 1-3, validate on 4-6, test on 7-9), normalization, training
and scoring.

`LocalBCIC2a` cuts the windows from local MOABB recordings of the same competition data: 4 s at 250 Hz, where the
Hub has 200 Hz. So scores are not comparable with the leaderboard. To audit the Hub version, which this
example has not been run on, use `bcic2a()` as the dataset: `run()` then downloads it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from braindecode_audit import load
from open_eeg_bench.backbone import ScratchBackbone
from open_eeg_bench.dataset import Dataset
from open_eeg_bench.default_configs.datasets import bcic2a
from open_eeg_bench.experiment import Experiment
from open_eeg_bench.finetuning import FullFinetune
from open_eeg_bench.head import OriginalHead
from open_eeg_bench.normalization import WindowZScore
from open_eeg_bench.training import Training
from pydantic import PrivateAttr

import eeg_nullcheck as nc


class KeepLearner(Training):
    """OpenEEGBench's SGD training, unchanged, that remembers the learner it built."""

    _learner: Any = PrivateAttr(None)
    _dataset: Any = PrivateAttr(None)

    def build_learner(self, *, val_set: Any, **kwargs: Any) -> Any:
        self._learner, self._dataset = super().build_learner(val_set=val_set, **kwargs), val_set.dataset
        return self._learner


class LocalBCIC2a(Dataset):
    """The bcic2a configuration with windows from local recordings. Built anew each time: setup() modifies them."""

    def load(self) -> Any:
        return load(list(range(1, 10)))


@dataclass(frozen=True)
class Audit:
    results: dict[str, Any]  # what Experiment.run() returned
    windows: nc.Windows
    split: dict[str, np.ndarray]
    y_pred: np.ndarray
    reports: tuple[nc.Report, ...]


def experiment(model: str, epochs: int = 20) -> Experiment:
    return Experiment(backbone=ScratchBackbone(model_cls=f"braindecode.models.{model}", normalization=WindowZScore()),
                      head=OriginalHead(), finetuning=FullFinetune(), dataset=LocalBCIC2a(**bcic2a().model_dump()),
                      training=KeepLearner(max_epochs=epochs), verbose=0)


def audit(exp: Experiment, claim: str, nuisances: Sequence[nc.Band | nc.Channels]) -> Audit:
    """Run an experiment whose training is a `KeepLearner`, then check its split, predictions and reliance."""
    results = exp.run()
    learner, dataset = exp.training._learner, exp.training._dataset
    subsets = exp.dataset.splitter.split(dataset, dataset.get_metadata().reset_index(drop=True))  # as in setup()
    split = {name: np.asarray(s.indices) for name, s in zip(("train", "val", "test"), subsets, strict=True)}
    test, info = subsets[2], dataset.datasets[0].raw.info
    windows = nc.Windows.from_braindecode(dataset, sfreq=info["sfreq"])
    y_pred, y_true = learner.predict(test), np.array([test[i][1] for i in range(len(test))])
    reports = [nc.check_split(windows, split, claim=claim),
               nc.check_predictions(windows, y_pred, train=split["train"], test=split["test"], claim=claim,
                                    y_true=y_true)]
    if nuisances:
        x_test = np.stack([test[i][0] for i in range(len(test))])  # after OpenEEGBench's normalization
        reports.append(nc.check_reliance(learner.predict, x_test, windows, test=split["test"], sfreq=info["sfreq"],
                                         nuisances=nuisances, ch_names=info["ch_names"]))
    return Audit(results, windows, split, y_pred, tuple(reports))


def main() -> None:
    a = audit(experiment("ShallowFBCSPNet"), "cross-subject", [nc.Band(8, 30), nc.Band(55, 95)])
    b = audit(experiment("EEGNet"), "cross-subject", [])
    print(f"OpenEEGBench's own score: {a.results['test_balanced_accuracy']:.3f}\n")
    difference = nc.compare(a.windows, a.y_pred, b.y_pred, test=a.split["test"], claim="cross-subject")
    for report in (*a.reports, difference):
        print(report, end="\n\n")


if __name__ == "__main__":
    main()
