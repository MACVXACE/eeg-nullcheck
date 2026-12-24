"""NC-V3-001 M5: the runs registered in docs/V3_PREREG.md. One process at a time; a result is never overwritten.

    .venv-torch/bin/python scripts/v3_proof.py stage-a results/v3/stage_a.json
    .venv-torch/bin/python scripts/v3_proof.py reliance results/v3/reliance.json braindecode
    .venv-torch/bin/python scripts/v3_proof.py reliance results/v3/reliance.json openeegbench

Stage A reads `*_events.tsv` of the public OpenEEGBench datasets, never `dataset.zarr/`. Dataset names after the output
file restrict it; development used `bcic2a` only. Unusable input raises before any floor is computed. Exit code 1 if a
stop rule (§7) fires on the results. `reliance` repeats the two examples, unchanged, on local BNCI2014_001.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from open_eeg_bench.default_configs.datasets import ALL_DATASETS
from scipy.optimize import brentq
from scipy.stats import f, ncf

import eeg_nullcheck as nc
from eeg_nullcheck.errors import WindowsInvalid
from eeg_nullcheck.floor import floor_predictions

ROOT = Path(__file__).resolve().parents[1]
FACTS = ROOT / "results/v3/openeegbench_windows.json"
SFREQ = 200
MARGIN = 0.02
FLOORS = ("group", "position", "neighbour")
# §3: dataset, the floors looked at, and whether at least one is predicted to be above chance
REGISTERED = {"V1": ("bcic2020_3", FLOORS, True), "P1": ("isruc_sleep", ("position",), True),
              "P2": ("physionet", ("position",), False), "P3": ("faced", ("position",), False),
              "P4": ("mdd_mumtaz2016", ("position",), False)}


def read(folder: Path) -> pd.DataFrame:
    """One row per window. Each events.tsv is one recording."""
    parts = []
    for path in sorted(folder.rglob("*_events.tsv")):
        entity = {k: m[1] for k in ("sub", "ses", "run") if (m := re.search(rf"(?:^|_){k}-([^_]+)", path.name))}
        events = pd.read_csv(path, sep="\t")
        # A file name without a session or run entity has only one: every such window gets the same label.
        parts.append(events.assign(recording=path.name, subject=entity["sub"], session=entity.get("ses", "none"),
                                   run=entity.get("run", "none")))
    return pd.concat(parts, ignore_index=True)


def check_input(name: str, table: pd.DataFrame, split: dict[str, Any]) -> None:
    """§7 and Addendum 1: counts as in the committed facts, times that agree, usable labels."""
    test, facts = table.iloc[split["test"]], json.loads(FACTS.read_text())[name]
    found = {"windows": len(table), "recordings": table["recording"].nunique(), "subjects": table["subject"].nunique(),
             "test_subjects": test["subject"].nunique(), "test_windows": len(test)}
    differs = {k: (v, facts[k]) for k, v in found.items() if v != facts[k]}
    if differs:
        raise WindowsInvalid(f"{name}: counts differ from {FACTS.name} (found, expected): {differs}")
    if ((table["onset"] * SFREQ).round() != table["sample"]).any():
        raise WindowsInvalid(f"{name}: sample and onset x {SFREQ} disagree")
    if table["value"].isna().any() or table["value"].nunique() < 2:
        raise WindowsInvalid(f"{name}: missing labels, or fewer than two classes")
    if not test["value"].isin(table.iloc[split["train"]]["value"]).all():
        raise WindowsInvalid(f"{name}: the test rows have a label that the training rows do not")
    registered = {dataset for dataset, _, _ in REGISTERED.values()}
    if name in registered and test["value"].nunique() != table["value"].nunique():
        raise WindowsInvalid(f"{name}: a class is absent from the test rows")


def floors(windows: nc.Windows, split: dict[str, Any], claim: str, chance: float) -> dict[str, Any]:
    """Every floor scored like a model's predictions, which gives the registered interval over test subjects."""
    train, test = split["train"], split["test"]
    fitted = floor_predictions(windows.table.drop(columns="y"), windows.y[train], train, test)
    out = {}
    for name in FLOORS:
        report = nc.check_predictions(windows, fitted[name][0], train=train, test=test, claim=claim)
        [e1] = [found.values for found in report.findings if found.code == "E1"]
        above = None if e1["lo"] is None else bool(e1["lo"] > chance and e1["score"] >= chance + MARGIN)
        out[name] = {**e1, "margin": e1["score"] - chance, "above_chance": above,
                     "known": float(fitted[name][1].mean())}
    return out


def resolution(n: int) -> dict[str, float]:
    """D1: the smallest exact sign-flip p, and the effect a paired t-test detects with 80% power at 0.05, two-sided."""
    critical = f.ppf(0.95, 1, n - 1)  # t squared; scipy's noncentral t gives NaN for few subjects
    effect = brentq(lambda d: ncf.sf(critical, 1, n - 1, n * d**2) - 0.8, 0.01, 50)
    return {"smallest_sign_flip_p": 2 / 2**n, "detectable_effect_sd": float(effect)}


def repeated(windows: nc.Windows, split: dict[str, Any]) -> dict[str, int]:
    """D2: test recordings whose full sequence of (time since first window, label) is also in a training recording."""
    table = windows.table.assign(time=lambda x: x["start"] - x.groupby("recording")["start"].transform("min"))

    def sequences(rows: Any) -> list[tuple[Any, ...]]:
        return [tuple(zip(g["time"], g["y"], strict=True)) for _, g in table.iloc[rows].groupby("recording")]

    known, tested = set(sequences(split["train"])), sequences(split["test"])
    return {"test_recordings": len(tested), "also_in_train": sum(s in known for s in tested)}


def audit(table: pd.DataFrame, split: dict[str, Any], claim: str) -> dict[str, Any]:
    chance = 1 / table["value"].nunique()  # Addendum 1: the labels present in the files
    start = table["sample"].to_numpy()
    windows = nc.Windows.from_columns(
        y=table["value"], subject=table["subject"], recording=table["recording"], session=table["session"],
        run=table["run"], start=start, stop=start + (table["duration"] * SFREQ).round().to_numpy(), sfreq=SFREQ)
    checked = nc.check_split(windows, split, claim=claim)
    n = int(table.iloc[split["test"]]["subject"].nunique())
    return {"claim": claim, "chance": chance, "rows": {k: len(v) for k, v in split.items()}, "test_subjects": n,
            "check_split": json.loads(checked.to_json()), "floors": floors(windows, split, claim, chance),
            "resolution": resolution(n), "repeated_label_order": repeated(windows, split)}


def stops(name: str, result: dict[str, Any]) -> list[str]:
    """The stop rules of §7 that need the results."""
    out = [f"{name}: check_split error {f['code']}" for f in result["check_split"]["findings"] if f["level"] == "error"]
    if result["claim"] == "cross-subject":
        out += [f"{name}: {k} floor differs from chance on a split by subject" for k in ("group", "neighbour")
                if abs(result["floors"][k]["margin"]) > 1e-9]
    if name == "bcic2a" and round(result["floors"]["position"]["score"], 3) != 0.355:  # O3, as printed in M4
        out.append("bcic2a: the position floor does not reproduce O3")
    return out


def judge(datasets: dict[str, Any]) -> dict[str, Any]:
    """§3: each prediction right or wrong. §8: what follows."""
    rows = {}
    for key, (name, looked, predicted) in REGISTERED.items():
        found = any(datasets[name]["floors"][f]["above_chance"] for f in looked)
        rows[key] = {"dataset": name, "floors": list(looked), "predicted_above_chance": predicted,
                     "above_chance": found, "prediction_correct": found == predicted}
    return {"predictions": rows, "P1_failed_stop_before_release": not rows["P1"]["above_chance"],
            "floors_found_information_outside_eeg": any(rows[k]["above_chance"] for k in ("V1", "P2", "P3", "P4"))}


def stage_a(out: Path, names: list[str]) -> int:
    public = [k for k, v in json.loads(FACTS.read_text()).items() if v["public"]]
    names = names or public
    inputs = {}
    for name in names:
        config = ALL_DATASETS[name]()
        folder = snapshot_download(config.hf_id, repo_type="dataset", revision=config.revision, max_workers=4,
                                   allow_patterns="sourcedata/*_events.tsv", token=False)
        table, splitter = read(Path(folder)), config.splitter
        # as PredefinedSplitter.split() does with explicit val_values, which all eight configurations have
        key = table[{"subject": "subject", "run": "run"}[splitter.metadata_key]]
        split = {side: np.flatnonzero(key.isin([str(v) for v in values])) for side, values in
                 (("train", splitter.train_values), ("val", splitter.val_values), ("test", splitter.test_values))}
        check_input(name, table, split)
        inputs[name] = (table, split, f"cross-{splitter.metadata_key}", config)
    datasets, stopped = {}, []
    for name, (table, split, claim, config) in inputs.items():
        datasets[name] = {"hf_id": config.hf_id, "revision": config.revision, "already_observed": name == "bcic2a",
                          "classes_configured": config.n_classes,
                          "labels_present": sorted(set(table["value"].tolist())),
                          **audit(table, split, claim)}
        stopped += stops(name, datasets[name])
        print(name, json.dumps({k: datasets[name][k] for k in ("test_subjects", "floors")}), flush=True)
    mismatch = {k: {"configured": d["classes_configured"], "present": len(d["labels_present"])}
                for k, d in datasets.items() if d["classes_configured"] != len(d["labels_present"])}
    print("classes configured and present differ:", mismatch or "nowhere")
    result = {"provenance": provenance(), "margin": MARGIN, "datasets": datasets, "stop_rules_fired": stopped,
              "class_count_mismatches": mismatch}
    if names == public:
        result["registered"] = judge(datasets)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print("stop rules fired:", stopped or "none")
    return 1 if stopped else 0


def reliance(out: Path, example: str) -> int:
    sys.path.insert(0, str(ROOT / "examples"))
    bands = [nc.Band(8, 30), nc.Band(55, 95)]
    if example == "braindecode":
        import braindecode_audit

        found: dict[str, Any] = {"reports": braindecode_audit.main()}
    elif example == "openeegbench":
        import openeegbench_audit as oeb

        # the calls of openeegbench_audit.main(), which prints its reports but does not return them
        a = oeb.audit(oeb.experiment("ShallowFBCSPNet"), "cross-subject", bands)
        b = oeb.audit(oeb.experiment("EEGNet"), "cross-subject", [])
        difference = nc.compare(a.windows, a.y_pred, b.y_pred, test=a.split["test"], claim="cross-subject")
        found = {"own_score": float(a.results["test_balanced_accuracy"]), "reports": [*a.reports, difference]}
        for report in found["reports"]:
            print(report, end="\n\n")
    else:
        raise ValueError(f"unknown example {example!r}")
    done = json.loads(out.read_text()) if out.exists() else {}
    found["reports"] = [json.loads(r.to_json()) for r in found["reports"]]
    out.write_text(json.dumps({**done, example: {"provenance": provenance(), **found}}, indent=2) + "\n")
    return 0


def provenance() -> dict[str, str]:
    commit = subprocess.run(["git", "describe", "--always", "--dirty", "--exclude=*"], cwd=ROOT, capture_output=True,
                            text=True, check=True).stdout.strip()
    packages = ("eeg-nullcheck", "open-eeg-bench", "braindecode", "torch", "numpy", "scikit-learn", "scipy")
    return {"commit": commit, **{p: version(p) for p in packages}}


def main(command: str, out: Path, rest: list[str]) -> int:
    done = json.loads(out.read_text()) if out.exists() else {}
    if (command == "stage-a" and done) or (command == "reliance" and rest[0] in done):
        raise FileExistsError(f"{out} already holds this run. One run counts (docs/V3_PREREG.md §6)")
    return stage_a(out, rest) if command == "stage-a" else reliance(out, rest[0])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], Path(sys.argv[2]), sys.argv[3:]))
