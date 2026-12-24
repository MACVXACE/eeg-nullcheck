"""Command-line interface (SPEC §2.5). The Python API covers everything else.

  eeg-nullcheck run --moabb BNCI2014_001 --classes left_hand,right_hand [--subjects 1 2 ...]
                    [--estimator ts-lr|psd-lr] --out reports/bnci2014_001/
  eeg-nullcheck run --bids /data/ds004504 --task eyesclosed --label participants.tsv:Group --classes A,C
                    --segment 2.0 [--line-freq 50] [--estimator ts-lr|psd-lr] --out reports/ds004504/
  eeg-nullcheck demo          # the locked demo configs in configs/demo/*.yaml
  eeg-nullcheck report nullcheck-report.json --out DIR      # re-render only; computes nothing (NC-36)

Every run writes DIR/nullcheck-report.json, DIR/nullcheck-report.html, DIR/figures/ and DIR/provenance.json.
`demo` writes each run to reports/demo/<config>/<estimator>/, copies its JSON and provenance.json to
results/demo/<config>/<estimator>/, and writes the index results/provenance.json (SPEC §9 item 1).
Errors of a run are not caught: a missing or hash-mismatched file stops the run with its numbered message.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

from eeg_nullcheck import __version__, require_v2
from eeg_nullcheck.config import locked
from eeg_nullcheck.errors import MissingDataError, MissingExtra

PACKAGES = ("numpy", "scipy", "scikit-learn", "pyriemann", "mne", "mne-bids", "moabb", "matplotlib")
REPORT_JSON, REPORT_HTML = "nullcheck-report.json", "nullcheck-report.html"
DEMO_CONFIGS, DEMO_OUT, DEMO_RESULTS = Path("configs/demo"), Path("reports/demo"), Path("results/demo")
DEMO_INDEX = Path("results/provenance.json")


@dataclass(frozen=True)
class RunSpec:
    """One audit: which builder, its arguments, which default estimator, where to write."""

    builder: str                       # "moabb" | "bids"
    estimator: str                     # "ts-lr" | "psd-lr"
    out: Path
    moabb: str | None = None
    subjects: tuple[str, ...] | None = None
    classes: tuple[str, ...] = ()
    bids: Path | None = None
    task: str | None = None
    label_column: str | None = None
    segment_s: float | None = None
    line_freq: float | None = None
    argv: tuple[str, ...] = field(default=(), compare=False)


def _classes(text: str) -> tuple[str, ...]:
    out = tuple(c.strip() for c in text.split(",") if c.strip())
    if len(out) < 2:
        raise argparse.ArgumentTypeError("--classes needs at least two comma-separated values")
    return out


def _label_column(text: str) -> str:
    src, sep, col = text.partition(":")
    if sep != ":" or src != "participants.tsv" or not col:
        raise argparse.ArgumentTypeError("--label must look like participants.tsv:<column>")
    return col


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="eeg-nullcheck",
        description="The v2 audit battery. Every command needs: pip install \"eeg-nullcheck[v2]\"",
        epilog="The v3 checks have no command: check_split, check_predictions, compare and check_reliance are Python "
               "functions and need no extra.")
    ap.add_argument("--version", action="version", version=f"eeg-nullcheck {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="audit one dataset with a default estimator and write the report")
    src = run.add_mutually_exclusive_group(required=True)
    src.add_argument("--moabb", metavar="NAME", help="verified MOABB dataset (BNCI2014_001, Lee2019_MI)")
    src.add_argument("--bids", type=Path, metavar="ROOT", help="BIDS root readable by mne_bids.read_raw_bids")
    run.add_argument("--classes", type=_classes, required=True, help="comma-separated class values")
    run.add_argument("--subjects", nargs="+", help="subject ids (default: all)")
    run.add_argument("--task", help="BIDS task (--bids only)")
    run.add_argument("--label", type=_label_column, help="participants.tsv:<column> (--bids only)")
    run.add_argument("--segment", type=float, help="segment length in s (--bids only; default: locked)")
    run.add_argument("--line-freq", type=float, help="required if the BIDS sidecar has no PowerLineFrequency")
    run.add_argument("--estimator", choices=("ts-lr", "psd-lr"), default="ts-lr")
    run.add_argument("--out", type=Path, required=True)

    sub.add_parser("demo", help="run the locked demo configs (configs/demo/*.yaml) into reports/demo/ and results/")

    rep = sub.add_parser("report", help="re-render HTML and figures from an existing nullcheck-report.json")
    rep.add_argument("json", type=Path)
    rep.add_argument("--out", type=Path, required=True)
    return ap


def spec_from_args(a: argparse.Namespace, argv: Sequence[str]) -> RunSpec:
    if a.bids is not None:
        missing = [f for f, v in (("--task", a.task), ("--label", a.label)) if v is None]
        if missing:
            raise SystemExit(f"eeg-nullcheck run --bids: missing {' '.join(missing)}")
        return RunSpec("bids", a.estimator, a.out, subjects=tuple(a.subjects) if a.subjects else None,
                       classes=a.classes, bids=a.bids, task=a.task, label_column=a.label, segment_s=a.segment,
                       line_freq=a.line_freq, argv=tuple(argv))
    extra = [f for f, v in (("--task", a.task), ("--label", a.label), ("--segment", a.segment),
                            ("--line-freq", a.line_freq)) if v is not None]
    if extra:
        raise SystemExit(f"eeg-nullcheck run --moabb: {' '.join(extra)} apply to --bids only")
    return RunSpec("moabb", a.estimator, a.out, moabb=a.moabb, subjects=tuple(a.subjects) if a.subjects else None,
                   classes=a.classes, argv=tuple(argv))


def demo_plan(config_dir: Path, out_root: Path) -> list[RunSpec]:
    """The locked demo runs: every configs/demo/*.yaml x its estimators, in file-name order.

    Raises MissingDataError when there is no config (e.g. a pip install run outside a repository checkout): the demo
    configs ship with the repository, not the wheel, and an empty plan must not pass as a completed demo."""
    cfg_paths = sorted(config_dir.glob("*.yaml"))
    if not cfg_paths:
        raise MissingDataError(
            f"`eeg-nullcheck demo` needs a repository checkout: no demo configs (*.yaml) in {config_dir.resolve()}. "
            "The configs are not shipped in the wheel. Run it from the root of a clone of "
            "https://github.com/MACVXACE/eeg-nullcheck, or use `eeg-nullcheck run` on your own data.")
    specs: list[RunSpec] = []
    for cfg_path in cfg_paths:
        cfg: dict[str, Any] = yaml.safe_load(cfg_path.read_text())
        for est in cfg["estimators"]:
            out = out_root / cfg_path.stem / est
            subjects = tuple(str(s) for s in cfg["subjects"]) if cfg.get("subjects") else None
            if cfg["builder"] == "moabb":
                specs.append(RunSpec("moabb", est, out, moabb=cfg["dataset"], subjects=subjects,
                                     classes=tuple(cfg["classes"])))
            elif cfg["builder"] == "bids":
                specs.append(RunSpec("bids", est, out, subjects=subjects, classes=tuple(cfg["classes"]),
                                     bids=Path(cfg["root"]).expanduser(), task=cfg["task"],
                                     label_column=_label_column(cfg["label"]), segment_s=cfg.get("segment_s")))
            else:
                raise ValueError(f"{cfg_path}: unknown builder {cfg['builder']!r}")
    return specs


def collect_demo(plan: Sequence[RunSpec], config_dir: Path, results_root: Path, index: Path) -> list[Path]:
    """Copy each demo run's report JSON and provenance.json to results_root/<config>/<estimator>/, then write the
    index `index`: the configs' and copies' SHA-256 plus each run's provenance. Reads run outputs; computes nothing.
    A missing run output raises (FileNotFoundError): a run is never skipped silently."""
    written: list[Path] = []
    runs: list[dict[str, Any]] = []
    for spec in plan:
        dest = results_root / spec.out.parent.name / spec.out.name
        dest.mkdir(parents=True, exist_ok=True)
        files = {}
        for name in (REPORT_JSON, "provenance.json"):
            data = (spec.out / name).read_bytes()
            (dest / name).write_bytes(data)
            written.append(dest / name)
            files[name] = {"path": (dest / name).as_posix(), "sha256": hashlib.sha256(data).hexdigest()}
        runs.append({"config": spec.out.parent.name, "estimator": spec.estimator, "report_dir": spec.out.as_posix(),
                     "files": files, "run_provenance": json.loads((spec.out / "provenance.json").read_text())})
    configs = {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(config_dir.glob("*.yaml"))}
    doc = {"generated_by": "eeg-nullcheck demo", "eeg_nullcheck_version": __version__, "configs": configs,
           "runs": runs}
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    written.append(index)
    return written


def run_provenance(argv: Sequence[str]) -> dict[str, Any]:
    """Who/what produced the report: git SHA of the checkout (if any), package versions, command line."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=Path(__file__).resolve().parent, capture_output=True, text=True,
                               check=True).stdout.strip()
        git_sha = sha + (" (uncommitted changes)" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        git_sha = "not a git checkout"
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = "not installed"
    return {"git_sha": git_sha, "packages": packages, "argv": ["eeg-nullcheck", *argv],
            "started": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}


def write_outputs(report: Any, out: Path, prov: dict[str, Any]) -> list[Path]:
    """JSON (if given an AuditResult), HTML, figures and provenance.json into `out`."""
    from eeg_nullcheck.probes.result import AuditResult
    from eeg_nullcheck.report import render_html, save_figures
    from eeg_nullcheck.report.json import as_report

    out.mkdir(parents=True, exist_ok=True)
    written = []
    if isinstance(report, AuditResult):
        written.append(report.to_json(out / REPORT_JSON))
    data = as_report(report)
    render_html(data, out / REPORT_HTML, run_provenance=prov)
    written.append(out / REPORT_HTML)
    written += save_figures(data, out / "figures")
    (out / "provenance.json").write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n")
    written.append(out / "provenance.json")
    return written


def execute(spec: RunSpec, argv: Sequence[str]) -> list[Path]:
    """Build the dataset, run the locked audit with a default estimator, write every artifact."""
    from eeg_nullcheck.builders import build_bids, build_moabb
    from eeg_nullcheck.pipelines import DEFAULTS
    from eeg_nullcheck.probes.audit import audit

    prov = run_provenance(argv)
    if spec.builder == "moabb":
        assert spec.moabb is not None
        subjects = [int(s) for s in spec.subjects] if spec.subjects else _all_subjects(spec.moabb)
        manifest = Path(os.environ.get("NULLCHECK_MANIFEST", "data/MANIFEST.sha256"))
        ds = build_moabb(spec.moabb, subjects, classes=spec.classes, manifest=manifest)
    else:
        assert spec.bids is not None and spec.task is not None and spec.label_column is not None
        ds = build_bids(spec.bids, spec.task, spec.label_column, spec.classes, segment_s=spec.segment_s,
                        line_freq=spec.line_freq, subjects=list(spec.subjects) if spec.subjects else None)
    result = audit(ds, estimator=DEFAULTS[spec.estimator](int(locked()["seed"])))
    prov["finished"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    return write_outputs(result, spec.out, prov)


def _all_subjects(name: str) -> list[int]:
    from eeg_nullcheck.builders import VERIFIED
    from eeg_nullcheck.errors import DatasetNotVerified

    if name not in VERIFIED:
        raise DatasetNotVerified(f"{name!r} is not in the v1.0 verified dataset list {sorted(VERIFIED)}")
    return [int(s) for s in VERIFIED[name].make().subject_list]


def main(argv: Sequence[str] | None = None) -> int:
    args_in = list(sys.argv[1:] if argv is None else argv)
    a = build_parser().parse_args(args_in)
    try:
        require_v2(f"eeg-nullcheck {a.command}")
    except MissingExtra as e:  # nothing has run yet; a traceback would bury the install command
        raise SystemExit(str(e)) from None
    if a.command == "run":
        written = execute(spec_from_args(a, args_in), args_in)
    elif a.command == "demo":
        written = []
        plan = demo_plan(DEMO_CONFIGS, DEMO_OUT)
        for spec in plan:
            print(f"[demo] {spec.moabb or spec.bids} {spec.estimator} -> {spec.out}", flush=True)
            written += execute(spec, args_in)
        written += collect_demo(plan, DEMO_CONFIGS, DEMO_RESULTS, DEMO_INDEX)
    else:
        prov = run_provenance(args_in)
        prov["rendered_from"] = str(a.json)
        written = write_outputs(a.json, a.out, prov)
    for p in written:
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
