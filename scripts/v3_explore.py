"""NC-V3-001 M5: exploratory checks of two Stage A results, made after the registered run. Nothing here was predicted.

    .venv-torch/bin/python scripts/v3_explore.py results/v3/exploratory.json

1. `bcic2020_3`: the registered position floor gave every test window one label. What does the same rule reach when it
   is fitted only on the training windows from the part of the recording that the test recordings cover?
2. `arithmetic_zyma2019`: how long are the recordings of each task? The task is the one in the file name.
Reads `*_events.tsv` only, never `dataset.zarr/`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from open_eeg_bench.default_configs.datasets import ALL_DATASETS

from v3_proof import SFREQ, audit, provenance, read


def load(name: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    config = ALL_DATASETS[name]()
    folder = snapshot_download(config.hf_id, repo_type="dataset", revision=config.revision, max_workers=4,
                               allow_patterns="sourcedata/*_events.tsv", token=False)
    table, splitter = read(Path(folder)), config.splitter
    first = table.groupby("recording")["sample"].transform("min")
    key = table[splitter.metadata_key]
    split = {side: np.flatnonzero(key.isin([str(v) for v in values]))
             for side, values in (("train", splitter.train_values), ("test", splitter.test_values))}
    return table.assign(time=(table["sample"] - first) / SFREQ), split


def main(out: Path) -> None:
    table, split = load("bcic2020_3")
    time = table["time"].to_numpy()
    last = {side: float(time[rows].max()) for side, rows in split.items()}
    early = {"train": split["train"][time[split["train"]] <= last["test"]], "test": split["test"]}
    refit = audit(table, early, "cross-run")
    imagined = {"last_window_start_s": last, "train_windows_used": len(early["train"]),
                "position_floor_fitted_on_the_test_period": refit["floors"]["position"]}

    table, split = load("arithmetic_zyma2019")
    table = table.assign(task=table["recording"].str.extract(r"_task-([^_]+)_", expand=False))
    lengths: dict[str, Any] = {}
    for side, rows in split.items():
        per = table.iloc[rows].groupby("recording").agg(task=("task", "first"), windows=("value", "size"),
                                                        seconds=("duration", "sum"))
        labels = table.iloc[rows].groupby("task")["value"].unique()
        lengths[side] = {str(task): {"recordings": len(g), "labels": sorted(labels[task].tolist()),
                                      "windows": [int(g["windows"].min()), int(g["windows"].max())],
                                      "seconds": [float(g["seconds"].min()), float(g["seconds"].max())]}
                         for task, g in per.groupby("task")}
    doc = {"note": "Exploratory, after the registered run. Not pre-registered.", "provenance": provenance(),
           "bcic2020_3": imagined, "arithmetic_zyma2019": {"recording_length_by_task": lengths}}
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
