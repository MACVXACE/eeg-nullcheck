"""NC-V3-001 M4: window lengths and label layout of the public OpenEEGBench datasets, from the Hub's events.tsv files.

    .venv-torch/bin/python scripts/v3_oeb_windows.py results/v3/openeegbench_windows.json

Needs open-eeg-bench 0.6.0, whose configurations pin the dataset revisions and the splits. Fetches `*_events.tsv` only,
never `dataset.zarr/`. It answers one question for M5: which datasets can `check_reliance` be used on? It needs
windows of about 2 s and test recordings with more than one label. It computes no split findings, floors or scores.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import snapshot_download
from huggingface_hub.errors import RepositoryNotFoundError
from open_eeg_bench.default_configs.datasets import ALL_DATASETS

KEYS = {"subject": "sub", "session": "ses", "run": "run"}


def facts(folder: Path, key: str, test_values: list[str]) -> dict[str, object]:
    parts = []
    for path in sorted(folder.rglob("*_events.tsv")):
        entity = {k: m[1] for k, short in KEYS.items() if (m := re.search(rf"(?:^|_){short}-([^_]+)", path.name))}
        events = pd.read_csv(path, sep="\t", usecols=["duration", "value"])
        parts.append(events.assign(recording=path.name, subject=entity["subject"], test=entity[key] in test_values))
    table = pd.concat(parts, ignore_index=True)
    test = table[table["test"]]
    mixed = test.groupby("recording")["value"].transform("nunique") > 1
    return {"window_seconds": sorted(table["duration"].round(3).unique().tolist()), "windows": len(table),
            "recordings": table["recording"].nunique(), "subjects": table["subject"].nunique(),
            "test_subjects": test["subject"].nunique(), "test_windows": len(test),
            "test_windows_in_recordings_with_several_labels": int(mixed.sum()),
            "test_subjects_in_recordings_with_several_labels": test[mixed]["subject"].nunique()}


def main(out: Path) -> None:
    result: dict[str, object] = {}
    for name, config in ALL_DATASETS.items():
        dataset = config()
        source = {"hf_id": dataset.hf_id, "revision": dataset.revision}
        try:
            folder = snapshot_download(dataset.hf_id, repo_type="dataset", revision=dataset.revision, max_workers=4,
                                       allow_patterns="sourcedata/*_events.tsv", token=False)
        except RepositoryNotFoundError:  # the Hub's answer for repositories that are not public
            result[name] = {**source, "public": False}
            continue
        splitter = dataset.splitter
        found = facts(Path(folder), splitter.metadata_key, [str(v) for v in splitter.test_values])
        result[name] = {**source, "public": True, "split_by": splitter.metadata_key, **found}
        print(name, found, flush=True)
    out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
