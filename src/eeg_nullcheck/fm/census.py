"""Module C: "The EEG Shortcut Tax" census (NC-V2-001, docs/V2_FM_PLAN.md §5.3-§5.5, docs/V2_PREREG_PACKET.md §6).

Every rule of the signed packet's §6 is enforced here; `scripts/shortcut_census.py` is a thin command line.

1. Frozen scope: `plan.json` pins the signed packet, the manifest, models.yaml, locked.yaml, eval/LOCK.sha256, the
   P7 fixtures, the v1.0 classical reports, the demo configs, the 18 embedding files and the 36 ordered units. Any
   drifted hash raises `PinDrift` before anything runs; a resume with a different plan raises `PlanChanged`.
2. `verify()` runs before every FM unit (task and pooled) and is never caught: NC-E016 stops the census.
3. MIRepNet rows are SKIPPED (channel map) with their reason and P7 state; nothing is dropped from any output.
4. Every matrix value is copied from a unit `nullcheck-report.json` or from `esfr()` over them (`aggregate`).
5. P7 is written as a word next to every FM label.
6. Classical `ts-lr`/`psd-lr` unit reports are compared field by field with the v1.0 demo reports
   (`compare_reports`); a failure stops the census and goes to BLOCKED.md.
7. An FM row whose `summary_state` differs from both classical rows is logged to BLOCKED.md with a hygiene audit;
   the census continues unless the audit finds a NullCheck bug (train/test overlap in a logged fit).
8. Outputs name model repos only.
9. `census.lock` (O_CREAT|O_EXCL), dataset-major order, atomic unit writes (tmp -> fsync -> os.replace, done.json
   last), resumable, n_jobs=1, P7 live once per card (the fetched bytes are stored in units/_p7/ and replayed).
"""

from __future__ import annotations

import contextlib
import datetime as dt
import gc
import hashlib
import io
import json
import math
import os
import re
import shutil
import socket
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, TextIO

import matplotlib as mpl
from matplotlib.figure import Figure

from eeg_nullcheck.config import LOCKED_CONFIG, locked
from eeg_nullcheck.container import AuditDataset
from eeg_nullcheck.errors import CardRevisionMismatch, MissingDataError
from eeg_nullcheck.fm import contamination, embeddings, harness
from eeg_nullcheck.fm.contamination import CardFacts, Getter
from eeg_nullcheck.pipelines import DEFAULTS
from eeg_nullcheck.probes.result import AI_DISCLOSURE, NON_CLAIMS, AuditResult
from eeg_nullcheck.report.figures import HEADLINE, INK, STYLE
from eeg_nullcheck.report.json import load_report, write_json

# --------------------------------------------------------------------------------------------- pins
SIGNED_PACKET_SHA256 = "1388c0cf74958a72775aa01592c29a8b556e64bc6fbd57fc8d5463c3afa50ac6"  # commit 5c57680, RUNLOG
MANIFEST_SHA256 = "241bc44fa47824aabbbbfafb9a570d864ac20667bc0ed5cfc68acba32dc44e40"       # packet §3, §8
PACKET = Path("docs/V2_PREREG_PACKET.md")
MANIFEST = Path("docs/V2_PREREG_MANIFEST.json")
RUNLOG = Path("docs/RUNLOG.md")
LOCK_FILE = Path("eval/LOCK.sha256")
FIXTURES = Path("tests/fixtures/hf_cards")
V1_ROOT = Path("results/demo")
CONFIGS = Path("configs/demo")
REPORT = "nullcheck-report.json"

PLAN_SCHEMA = "nullcheck-census-plan/1"
CENSUS_SCHEMA = "nullcheck-census/1"
P7_SCHEMA = "nullcheck-census-p7/1"
DATASETS = ("ds004504", "BNCI2014_001", "Lee2019_MI")                     # packet §2 order: D-A, D-B, D-C
TAGS = {"ds004504": "D-A", "BNCI2014_001": "D-B", "Lee2019_MI": "D-C"}
CLASSICAL = ("ts-lr", "psd-lr")
FM_ROSTER = ("cbramod-pretrained", "eegpt-pretrained", "labram-pretrained", "STEEGFormer-base", "signal-jepa")
SKIPPED_ROSTER = ("mirepnet-pretrained",)                                  # D4: no npz on any dataset
POOLED_DATASETS = ("BNCI2014_001", "Lee2019_MI")                           # Q6: ESFR needs a pooled P3 run there
POOLED_REFERENCE = "psd-lr"
N_JOBS = 1                                                                  # packet §6 rule 9, owner Q10
COUNTS = {"rows": 24, "audited": 21, "p7_only": 3, "pooled": 12, "units": 36}  # packet §1.3
POOLED_ROLE = "pooled representation diagnostic (owner Q6)"

# Packet §5: fixed cell sets (values only, owner decision S2 = (a)).
FH1 = {"BNCI2014_001": ("STEEGFormer-base", ("cbramod-pretrained", "eegpt-pretrained", "signal-jepa")),
       "Lee2019_MI": ("signal-jepa", ("cbramod-pretrained", "eegpt-pretrained")),
       "ds004504": None}
FH3 = {"STEEGFormer-base": ("BNCI2014_001", ("ds004504", "Lee2019_MI")),
       "signal-jepa": ("Lee2019_MI", ("ds004504", "BNCI2014_001"))}

# Packet §6 rule 6.
FLOAT_ABS_TOL = 1e-6
IGNORED_PATHS = frozenset({("created",), ("estimator",), ("oracle", "n_jobs"), ("oracle", "python"),
                           ("oracle", "version"), ("provenance", "mne_version"), ("provenance", "moabb_version"),
                           ("provenance", "mne_bids_version"), ("provenance", "root")})
IGNORED_KEYS = frozenset({"runtime_s"})
MASKED_KEYS = frozenset({"reason", "notes", "deviations", "not_scored"})
NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?!\w)")


class PinDrift(MissingDataError):
    """A census input differs from the signed pre-registration (packet §6 rule 1)."""


class CensusStop(RuntimeError):
    """The census stops (lock held, plan changed, Rule 6 failure, NullCheck bug found by Rule 7)."""


class CensusLocked(CensusStop):
    pass


class PlanChanged(CensusStop):
    pass


class ConsistencyFailure(CensusStop):
    pass


# --------------------------------------------------------------------------------------------- hashing
def _canonical(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def expect_sha256(path: Path, want: str, what: str) -> str:
    """SHA-256 of `path`, which must equal `want` (PinDrift otherwise)."""
    if not path.is_file():
        raise PinDrift(f"census pin: {what} {path} is missing")
    have = embeddings.sha256_file(path)
    if have != want:
        raise PinDrift(f"census pin drift: {what} {path} is {have}, pinned {want}")
    return have


def _sums(path: Path) -> dict[str, str]:
    """'<sha256>  <relative path>' lines -> {relative path: sha256}."""
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            sha, rel = line.split("  ", 1)
            out[rel] = sha
    return out


def load_pins(repo: Path, packet_sha256: str = SIGNED_PACKET_SHA256,
              manifest_sha256: str = MANIFEST_SHA256) -> tuple[dict[str, Any], dict[str, Any]]:
    """Check every repository pin of packet §6 rule 1; return (manifest, pins). Data files: check_data_files."""
    expect_sha256(repo / PACKET, packet_sha256, "signed V2 pre-registration packet")
    if packet_sha256 not in (repo / RUNLOG).read_text():
        raise PinDrift(f"census pin: {RUNLOG} does not record the signed packet SHA-256 {packet_sha256}")
    if manifest_sha256 not in (repo / PACKET).read_text():
        raise PinDrift(f"census pin: the signed packet does not pin the manifest SHA-256 {manifest_sha256}")
    expect_sha256(repo / MANIFEST, manifest_sha256, "pre-registration manifest")
    manifest: dict[str, Any] = json.loads((repo / MANIFEST).read_text())
    repo_files = {rel: expect_sha256(repo / rel, sha, "manifest-pinned file")
                  for rel, sha in sorted(manifest["repo_files"].items())}
    lines = (repo / LOCK_FILE).read_text().splitlines()
    if lines[0] != manifest["lock_gate"]:
        raise PinDrift(f"census pin drift: {LOCK_FILE} is '{lines[0]}', pinned '{manifest['lock_gate']}'")
    for line in lines[1:]:
        if line.strip():
            sha, rel = line.split("  ", 1)
            expect_sha256(repo / rel, sha, "hash-locked oracle file")
    installed = embeddings.sha256_file(LOCKED_CONFIG)
    if installed != manifest["repo_files"]["src/eeg_nullcheck/core/locked.yaml"]:
        raise PinDrift(f"census pin drift: the imported locked.yaml {LOCKED_CONFIG} is {installed}")
    cfg = locked()
    have_locked = {"seed": cfg["seed"], "n_perm_estimator": cfg["stats"]["n_perm_estimator"],
                   "n_perm_cheap": cfg["stats"]["n_perm_cheap"], "bootstrap_b": cfg["stats"]["bootstrap_b"],
                   "ci": list(cfg["stats"]["ci"]), "near_chance_delta": cfg["verdicts"]["near_chance_delta"]}
    if have_locked != manifest["locked"]:
        raise PinDrift(f"census pin drift: locked values {have_locked} != pinned {manifest['locked']}")
    fixtures = {rel: expect_sha256(repo / FIXTURES / rel, sha, "P7 fixture")
                for rel, sha in sorted(_sums(repo / FIXTURES / "SHA256SUMS").items())}
    for name, m in manifest["models"].items():
        if fixtures.get(f"{m['fixture']}/README.md") != m["readme_sha256"]:
            raise PinDrift(f"census pin drift: the P7 fixture README of {name} is not {m['readme_sha256']}")
    pins = {"packet": {"path": PACKET.as_posix(), "sha256": packet_sha256},
            "manifest": {"path": MANIFEST.as_posix(), "sha256": manifest_sha256},
            "repo_files": repo_files,
            "oracle": {"lock_file": LOCK_FILE.as_posix(), "lock_file_sha256": repo_files[LOCK_FILE.as_posix()],
                       "gate": manifest["lock_gate"], "oracle_sha256": harness.oracle_sha256(),
                       "locked_yaml_sha256": installed},
            "locked": have_locked, "fixtures": fixtures}
    return manifest, pins


def check_data_files(emb_dir: Path, files: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The 18 embedding files (15 npz with matching sidecars, 3 .skipped.json): every byte pinned, nothing extra."""
    out = []
    for f in files:
        path = emb_dir / f["file"]
        expect_sha256(path, f["sha256"], "embedding file")
        if f["kind"] == "npz" and embeddings.read_sidecar(path) != f["sha256"]:
            raise PinDrift(f"census pin drift: {path}.sha256 does not hold {f['sha256']}")
        out.append({k: f[k] for k in ("file", "sha256", "kind", "dataset_id", "model")})
    listed = {f["file"] for f in files} | {f"{f['file']}.sha256" for f in files if f["kind"] == "npz"}
    extra = sorted(p.name for p in emb_dir.iterdir() if not p.name.startswith(".") and p.name not in listed)
    if extra:
        raise PinDrift(f"census pin: {emb_dir} holds files outside the signed manifest: {extra}")
    return out


def v1_reports(repo: Path, manifest: dict[str, Any]) -> dict[str, str]:
    """{<stem>/<estimator>: SHA-256} of the six v1.0 classical reports, each checked against results/demo/SHA256SUMS."""
    sums = _sums(repo / V1_ROOT / "SHA256SUMS")
    out = {}
    for ds in DATASETS:
        stem = manifest["datasets"][ds]["export_dir"]
        for est in CLASSICAL:
            rel = (V1_ROOT / stem / est / REPORT).as_posix()
            if rel not in sums:
                raise PinDrift(f"census pin: {rel} is not listed in {V1_ROOT / 'SHA256SUMS'}")
            out[f"{stem}/{est}"] = expect_sha256(repo / rel, sums[rel], "v1.0 classical report")
    return out


# --------------------------------------------------------------------------------------------- plan
def _file(files: Sequence[dict[str, Any]], ds: str, model: str) -> dict[str, Any]:
    hit = [f for f in files if f["dataset_id"] == ds and f["model"] in (model, f"braindecode/{model}")]
    if len(hit) != 1:
        raise PinDrift(f"census pin: expected one manifest file for {ds} x {model}, found {len(hit)}")
    return hit[0]


def make_units(manifest: dict[str, Any], files: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The 36 ordered units: dataset-major; ts-lr, psd-lr, 5 FMs, MIRepNet (P7 only), then the pooled P3 runs."""
    units: list[dict[str, Any]] = []
    for ds in DATASETS:
        stem = manifest["datasets"][ds]["export_dir"]
        base = {"dataset_id": ds, "tag": TAGS[ds], "stem": stem, "config": (CONFIGS / f"{stem}.yaml").as_posix()}

        def fm(model: str, kind: str, base: dict[str, Any] = base) -> dict[str, Any]:
            m = manifest["models"][model]
            f = _file(files, base["dataset_id"], model)
            eid = f"fm:{model}@{m['revision'][:12]}"
            return {**base, "kind": kind, "estimator_id": eid, "model": model, "repo": m["repo"],
                    "revision": m["revision"], "file": f["file"], "sha256": f["sha256"]}

        task: list[dict[str, Any]] = [{**base, "kind": "classical", "estimator_id": e, "model": None, "repo": None,
                                       "revision": None, "file": None, "sha256": None} for e in CLASSICAL]
        task += [fm(m, "fm") for m in FM_ROSTER] + [fm(m, "skipped") for m in SKIPPED_ROSTER]
        for u in task:
            u.update(fit_scope="auto", probes="all",
                     role="P7 only (SKIPPED, channel map)" if u["kind"] == "skipped" else "task")
        pooled = []
        if ds in POOLED_DATASETS:
            ref = next(u for u in task if u["estimator_id"] == POOLED_REFERENCE)
            for u in [ref] + [u for u in task if u["kind"] == "fm"]:
                pooled.append({**u, "kind": "pooled_" + u["kind"], "fit_scope": "pooled", "probes": ["P3"],
                               "role": POOLED_ROLE})
        units += task + pooled
    for u in units:
        slug = u["estimator_id"].replace("fm:", "fm_")
        u["key"] = f"{u['stem']}/{'pooled-p3_' if u['kind'].startswith('pooled') else ''}{slug}"
        u["key_sha256"] = _sha_bytes(_canonical({k: v for k, v in u.items() if k != "key_sha256"}))
    n = {"rows": sum(not u["kind"].startswith("pooled") for u in units),
         "audited": sum(u["kind"] in ("classical", "fm") for u in units),
         "p7_only": sum(u["kind"] == "skipped" for u in units),
         "pooled": sum(u["kind"].startswith("pooled") for u in units), "units": len(units)}
    if n != COUNTS:
        raise PinDrift(f"census scope {n} != the signed packet §1.3 {COUNTS}")
    return units


def assemble_plan(manifest: dict[str, Any], pins: dict[str, Any], files: list[dict[str, Any]],
                  v1: dict[str, str], configs: dict[str, str]) -> dict[str, Any]:
    """plan.json content: deterministic (no timestamps, no absolute paths), JSON-normalised and sharing no object
    with its inputs."""
    plan = {
        "schema": PLAN_SCHEMA, "ticket": "NC-V2-001", "pins": pins, "files": files, "v1_reports": v1,
        "configs": configs,
        "datasets": [{"dataset_id": ds, "tag": TAGS[ds], **{k: manifest["datasets"][ds][k] for k in (
            "export_dir", "container_sha256", "export_json_sha256", "n_epochs", "n_pre_valid")}} for ds in DATASETS],
        "p7": {"cards": [{"model": name, **{k: manifest["models"][name][k] for k in (
            "repo", "revision", "readme_sha256", "fixture")}} for name in (*FM_ROSTER, *SKIPPED_ROSTER)],
               "expected": manifest["p7_offline"], "mode": "live, once per card per census (packet §6 rule 9)"},
        "units": make_units(manifest, files), "counts": COUNTS,
        "hypotheses": {"FH1": FH1, "FH2": {"fms": FM_ROSTER, "versus": CLASSICAL, "datasets": DATASETS},
                       "FH3": FH3, "FH4": {"fms": FM_ROSTER, "task": ["ds004504"], "pooled": POOLED_DATASETS},
                       "reporting": "values only (owner decision S2 = (a))"},
        "execution": {"n_jobs": N_JOBS, "order": "dataset-major", "lock": "census.lock (O_CREAT|O_EXCL)",
                      "writes": "tmp -> fsync -> os.replace, done.json last", "record_fits": True},
    }
    normalised: dict[str, Any] = json.loads(_canonical(plan))
    return normalised


def build_plan(repo: Path, data_dir: Path) -> dict[str, Any]:
    """Check every pin (repository, data, v1.0 reports) and return the frozen plan."""
    manifest, pins = load_pins(repo)
    files = check_data_files(data_dir / "embeddings", manifest["files"])
    configs = {(CONFIGS / f"{manifest['datasets'][ds]['export_dir']}.yaml").as_posix(): embeddings.sha256_file(
        repo / CONFIGS / f"{manifest['datasets'][ds]['export_dir']}.yaml") for ds in DATASETS}
    return assemble_plan(manifest, pins, files, v1_reports(repo, manifest), configs)


def write_or_check_plan(out: Path, plan: dict[str, Any]) -> str:
    """Write plan.json once; a later run must present byte-identical scope (PlanChanged otherwise)."""
    data = _canonical(plan)
    path = out / "plan.json"
    if path.exists():
        old = path.read_bytes()
        if old != data:
            raise PlanChanged(f"{path} (SHA-256 {_sha_bytes(old)}) differs from this run's plan "
                              f"({_sha_bytes(data)}); scope cannot change mid-census (packet §6 rule 1)")
        return _sha_bytes(old)
    return atomic_write(path, data)


# --------------------------------------------------------------------------------------------- io
def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _commit(tmp: Path, path: Path) -> str:
    with open(tmp, "rb+") as f:
        data = f.read()
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)
    return _sha_bytes(data)


def atomic_write(path: Path, data: bytes) -> str:
    """tmp -> fsync -> os.replace; returns the SHA-256 of what was written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(data)
    return _commit(tmp, path)


def atomic_report(result: AuditResult, path: Path) -> str:
    """The v1.0 report writer (report.json.write_json = AuditResult.to_json) into a tmp file, then committed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    write_json(result, tmp)
    return _commit(tmp, path)


@contextlib.contextmanager
def census_lock(out: Path) -> Iterator[Path]:
    """census.lock with PID and host. A held or stale lock is reported, never removed."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "census.lock"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise CensusLocked(_describe_lock(path)) from None
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps({"pid": os.getpid(), "host": socket.gethostname(),
                            "started_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}) + "\n")
        f.flush()
        os.fsync(f.fileno())
    try:
        yield path
    finally:
        path.unlink()


def _describe_lock(path: Path) -> str:
    text = path.read_text().strip()
    try:
        info = json.loads(text)
    except ValueError:
        return f"{path} exists and is unreadable ({text!r}); another census may be running. Not removed."
    state = "on another host"
    if info.get("host") == socket.gethostname():
        try:
            os.kill(int(info["pid"]), 0)
            state = "and that process is running"
        except ProcessLookupError:
            state = "but no such process exists (stale lock; remove it by hand after checking)"
        except PermissionError:
            state = "and that process is running"
    return f"{path} is held by pid {info.get('pid')} on {info.get('host')} {state}. Not removed."


def unit_dir(out: Path, unit: dict[str, Any]) -> Path:
    return out / "units" / str(unit["key"])


def unit_complete(out: Path, unit: dict[str, Any], plan_sha: str) -> bool:
    """Complete only if done.json names this unit and plan, and every file it lists has its recorded SHA-256."""
    d = unit_dir(out, unit)
    try:
        done = json.loads((d / "done.json").read_text())
    except (OSError, ValueError):
        return False
    if done.get("unit_key_sha256") != unit["key_sha256"] or done.get("plan_sha256") != plan_sha:
        return False
    files = done.get("files")
    if not isinstance(files, dict) or not files:
        return False
    return all((d / n).is_file() and embeddings.sha256_file(d / n) == s for n, s in files.items())


def _finish(out: Path, unit: dict[str, Any], plan_sha: str, files: dict[str, str]) -> None:
    atomic_write(unit_dir(out, unit) / "done.json", _canonical(
        {"unit": unit["key"], "unit_key_sha256": unit["key_sha256"], "plan_sha256": plan_sha, "files": files}))


def append_blocked(path: Path, marker: str, text: str) -> bool:
    """Append an entry to BLOCKED.md unless one with this marker is already there. Returns True if appended."""
    tag = f"<!-- {marker} -->"
    if path.exists() and tag in path.read_text():
        return False
    with open(path, "a") as f:
        f.write(f"\n{text.rstrip()}\n{tag}\n")
        f.flush()
        os.fsync(f.fileno())
    return True


# --------------------------------------------------------------------------------------------- rule 6
@dataclass(frozen=True)
class Difference:
    path: str
    rule: str
    census: Any
    v1: Any


def _path(p: Sequence[str | int]) -> str:
    return ".".join(str(x) for x in p)


def _masked(p: Sequence[str | int]) -> bool:
    names = [x for x in p if isinstance(x, str)]
    return bool(names) and names[-1] in MASKED_KEYS


def compare_masked(a: str, b: str) -> str | None:
    """Packet §6 rule 6 for strings with printed numbers: identical once numbers are masked, and each number within
    one unit of its last printed digit (same printed precision). Returns the failed rule or None."""
    if NUMBER_RE.sub("#", a) != NUMBER_RE.sub("#", b):
        return "masked text differs"
    for x, y in zip(NUMBER_RE.findall(a), NUMBER_RE.findall(b), strict=True):
        dx, dy = Decimal(x), Decimal(y)
        ex, ey = dx.as_tuple().exponent, dy.as_tuple().exponent
        if ex != ey or not isinstance(ex, int):
            return f"printed precision differs ({x} vs {y})"
        if abs(dx - dy) > Decimal(1).scaleb(ex):
            return f"printed number differs by more than one unit in its last digit ({x} vs {y})"
    return None


def compare_reports(census: dict[str, Any], v1: dict[str, Any]) -> dict[str, Any]:
    """Field-by-field Rule 6 comparison of a census classical report with its v1.0 report.

    Exact: key sets, list lengths, ints, bools, nulls and strings (states, hashes, config). Floats: |d| <= 1e-6.
    Strings under reason/notes/deviations/not_scored: compare_masked. Not compared (values recorded side by side):
    IGNORED_PATHS and every runtime_s. Differences are listed in traversal order (sorted keys)."""
    diffs: list[Difference] = []
    ignored: dict[str, dict[str, Any]] = {}
    n = 0

    def walk(a: Any, b: Any, p: tuple[str | int, ...]) -> None:
        nonlocal n
        if p in IGNORED_PATHS or (p and p[-1] in IGNORED_KEYS):
            ignored[_path(p)] = {"census": a, "v1": b}
            return
        if isinstance(a, dict) and isinstance(b, dict):
            if set(a) != set(b):
                diffs.append(Difference(_path(p), "key set", sorted(set(a) - set(b)), sorted(set(b) - set(a))))
                return
            for k in sorted(a):
                walk(a[k], b[k], (*p, k))
            return
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                diffs.append(Difference(_path(p), "list length", len(a), len(b)))
                return
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                walk(x, y, (*p, i))
            return
        n += 1
        kind = {type(a), type(b)}
        if len(kind) != 1 or isinstance(a, dict | list):
            diffs.append(Difference(_path(p), "type", type(a).__name__, type(b).__name__))
        elif isinstance(a, float):
            if not abs(a - b) <= FLOAT_ABS_TOL:
                diffs.append(Difference(_path(p), f"float |census - v1.0| > {FLOAT_ABS_TOL:g}", a, b))
        elif isinstance(a, str) and _masked(p):
            rule = compare_masked(a, b)
            if rule is not None:
                diffs.append(Difference(_path(p), rule, a, b))
        elif a != b:
            diffs.append(Difference(_path(p), "exact", a, b))

    walk(census, v1, ())
    return {"passed": not diffs, "n_values_compared": n, "n_differences": len(diffs),
            "first_difference": asdict(diffs[0]) if diffs else None,
            "differences": [asdict(d) for d in diffs[:50]], "ignored": ignored,
            "rules": {"float_abs_tol": FLOAT_ABS_TOL, "masked_keys": sorted(MASKED_KEYS),
                      "ignored_paths": sorted(".".join(p) for p in IGNORED_PATHS),
                      "ignored_keys": sorted(IGNORED_KEYS)}}


# --------------------------------------------------------------------------------------------- rule 7
def surprising_cells(states: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    """Packet §6 rule 7 trigger: {dataset: {estimator_id: summary_state}} -> FM rows whose locked summary_state
    differs from both classical rows of the same dataset."""
    out = []
    for ds, row in states.items():
        classical = [row.get(e) for e in CLASSICAL]
        if any(s is None for s in classical):
            continue
        for eid, s in row.items():
            if eid.startswith("fm:") and all(s != c for c in classical):
                out.append({"dataset_id": ds, "estimator_id": eid, "summary_state": s,
                            "classical": dict(zip(CLASSICAL, classical, strict=True))})
    return out


def hygiene_audit(report: dict[str, Any], unit_rec: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """The Rule 7 follow-up record (fit indices, split, verify() record, per-probe states) and, if found, the
    NullCheck bug (a logged fit whose train and test rows overlap, or no fit log at all)."""
    fits = unit_rec.get("harness", {}).get("fit_log")
    bug = None
    if not isinstance(fits, list) or not fits:
        bug = "no fit log was recorded for this unit (record_fits=True is required)"
        fits = []
    overlap = [f"{f['probe']}/{f['fold']}" for f in fits if not f["disjoint"]]
    if overlap:
        bug = f"train and test rows overlap in {len(overlap)} logged fits: {overlap[:5]}"
    p1 = report["probes"].get("P1", {}).get("metrics", {})
    audit = {
        "fit_indices": {"n_logged_fits": len(fits), "all_disjoint": not overlap,
                        "per_probe": {p: sum(f["probe"] == p for f in fits)
                                      for p in sorted({f["probe"] for f in fits})}},
        "split": {"user_split": report["user_split"], "scopes": report["scopes"],
                  "honest_split": report["honest"].get("honest_split"),
                  "p1": {k: p1.get(k) for k in ("claim", "required_unit", "n_folds", "folds_sharing_required_unit")}},
        "verify": unit_rec.get("verify"),
        "probes": {k: v["verdict"] for k, v in sorted(report["probes"].items())},
    }
    return audit, bug


# --------------------------------------------------------------------------------------------- P7
def _probe_dict(pr: Any) -> dict[str, Any]:
    d: dict[str, Any] = json.loads(json.dumps(asdict(pr), sort_keys=True, allow_nan=False))
    return d


def _recording(get: Getter, seen: dict[str, bytes]) -> Getter:
    def rec(url: str) -> bytes:
        data = get(url)
        if url in seen and seen[url] != data:
            raise CardRevisionMismatch(f"{url} returned different bytes within one census fetch")
        seen[url] = data
        return data
    return rec


def _replay(seen: dict[str, bytes]) -> Getter:
    def rep(url: str) -> bytes:
        contamination.check_url(url)
        if url not in seen:
            raise CardRevisionMismatch(f"{url} was not fetched when this census ran P7 (units/_p7)")
        return seen[url]
    return rep


def p7_stage(plan: dict[str, Any], out: Path, get: Getter) -> dict[str, CardFacts]:
    """P7 live once per card per census. The fetched bytes and the per-dataset P7 results are stored in
    units/_p7/<model>.json; a resumed census re-parses those bytes instead of fetching again. A card whose commit
    or README SHA differs from the pin, or whose P7 states differ from the pre-registered ones, stops the census."""
    facts: dict[str, CardFacts] = {}
    for card in plan["p7"]["cards"]:
        name, repo = card["model"], card["repo"]
        path = out / "units" / "_p7" / f"{name}.json"
        if path.exists():
            rec = json.loads(path.read_text())
            seen = {r["url"]: r["text"].encode() for r in rec["responses"]}
            for r in rec["responses"]:
                if _sha_bytes(r["text"].encode()) != r["sha256"]:
                    raise CardRevisionMismatch(f"{path}: stored response for {r['url']} fails its SHA-256")
            f = contamination.fetch_live(repo, _replay(seen))
        else:
            seen = {}
            f = contamination.fetch_live(repo, _recording(get, seen))
            rec = {"schema": P7_SCHEMA, "model": name, "repo": repo, "fetched_utc": f.fetched_utc,
                   "responses": [{"url": u, "sha256": _sha_bytes(b), "text": b.decode()} for u, b in seen.items()]}
        if f.commit_sha != card["revision"] or f.readme_sha256 != card["readme_sha256"]:
            raise CardRevisionMismatch(f"{repo}: live card is {f.commit_sha} README {f.readme_sha256}; pinned "
                                       f"{card['revision']} README {card['readme_sha256']} (packet §2)")
        results = {}
        for ds in DATASETS:
            pr = contamination.audit_card(f, ds)
            rules = sorted({t["rule"] for t in pr.metrics["triggers"]})
            want = plan["p7"]["expected"][name][ds]
            if pr.verdict.state.value != want["state"] or rules != want["rules"]:
                raise CardRevisionMismatch(f"{repo} x {ds}: live P7 {pr.verdict.state.value} {rules} != "
                                           f"pre-registered {want['state']} {want['rules']} (packet §2)")
            results[ds] = _probe_dict(pr)
        if not path.exists():
            rec["commit_sha"], rec["readme_sha256"], rec["p7"] = f.commit_sha, f.readme_sha256, results
            atomic_write(path, _canonical(rec))
        facts[name] = f
    return facts


# --------------------------------------------------------------------------------------------- execution
BuildFn = Callable[[Path], tuple[AuditDataset, str]]


@dataclass
class Hooks:
    """What the census calls. Production uses the defaults; `build` is scripts/export_fm_container.build."""

    build: BuildFn
    verify: Callable[..., dict[str, Any]] = embeddings.verify
    run_audit: Callable[..., tuple[AuditResult, dict[str, Any]]] = harness.run_audit
    container_sha256: Callable[[AuditDataset], str] = embeddings.container_sha256
    get: Getter = contamination.http_get
    stream: TextIO = field(default_factory=lambda: sys.stderr)


def _hm(seconds: float) -> str:
    m = round(seconds / 60)
    return f"{m // 60}h{m % 60:02d}m"


def _blocked_rule6(unit: dict[str, Any], cmp: dict[str, Any], census_sha: str, v1_path: str, v1_sha: str) -> str:
    d = cmp["first_difference"]
    return (f"## {dt.date.today().isoformat()} — NC-V2-001 census stopped: Rule 6 classical consistency failure "
            f"({unit['key']})\n\n"
            f"- **First differing path:** `{d['path']}` ({d['rule']}): census `{d['census']!r}`, v1.0 `{d['v1']!r}`.\n"
            f"- {cmp['n_differences']} difference(s) in {cmp['n_values_compared']} compared values; the first 50 "
            f"are in `units/{unit['key']}/unit.json`.\n"
            f"- Census report SHA-256 `{census_sha}`; v1.0 `{v1_path}` SHA-256 `{v1_sha}`.\n"
            "- Presumed NullCheck bug (packet §6 rule 6). No tolerance is widened. The census stopped; this unit "
            "has no done.json.")


def _blocked_rule7(cell: dict[str, Any], unit: dict[str, Any], audit: dict[str, Any], bug: str | None) -> str:
    probes = "; ".join(f"{k} {v['state']} ({v['reason']})" for k, v in audit["probes"].items())
    fi = audit["fit_indices"]
    return (f"## {dt.date.today().isoformat()} — NC-V2-001 census Rule 7 surprising cell: {cell['dataset_id']} x "
            f"{cell['estimator_id']}\n\n"
            f"- **Trigger:** FM summary_state {cell['summary_state']} differs from both classical rows "
            f"({', '.join(f'{k} {v}' for k, v in cell['classical'].items())}). Presumed a NullCheck bug until this "
            "audit is cleared; not cited before then (CLAUDE.md §6).\n"
            f"- **Fit indices:** {fi['n_logged_fits']} logged fold fits, all train/test disjoint: "
            f"{fi['all_disjoint']}; per probe {fi['per_probe']}.\n"
            f"- **Split:** user `{audit['split']['user_split']}`, honest `{audit['split']['honest_split']}`, scopes "
            f"{audit['split']['scopes']}, P1 {audit['split']['p1']}.\n"
            f"- **verify():** npz `{(audit['verify'] or {}).get('npz_sha256')}`, container "
            f"`{(audit['verify'] or {}).get('container_sha256')}`, checks {(audit['verify'] or {}).get('checks')}.\n"
            f"- **Per-probe states:** {probes}.\n"
            f"- **Unit:** `units/{unit['key']}/`.\n"
            + (f"- **NullCheck bug found:** {bug}. The census stopped; owner ticket needed. Nothing fixed in place.\n"
               if bug else "- Descriptive only: the census continued; no rule, threshold, verdict or cell set "
                           "changed (packet §6 rule 7).\n"))


def run_unit(unit: dict[str, Any], ds: AuditDataset | None, *, repo: Path, data_dir: Path, out: Path,
             plan: dict[str, Any], plan_sha: str, cards: dict[str, CardFacts], hooks: Hooks,
             p6_cache: Path, blocked: Path) -> None:
    """One unit from scratch. FM units call verify() first, uncaught. done.json is written last."""
    d = unit_dir(out, unit)
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    kind = unit["kind"]
    if kind == "skipped":
        src = data_dir / "embeddings" / unit["file"]
        expect_sha256(src, unit["sha256"], "embedding file")
        sha = atomic_write(d / "skipped.json", src.read_bytes())
        _finish(out, unit, plan_sha, {"skipped.json": sha})
        return
    assert ds is not None
    seed = int(locked()["seed"])
    rec: dict[str, Any] = {"unit": unit, "started_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
    if kind in ("fm", "pooled_fm"):
        npz = data_dir / "embeddings" / unit["file"]
        rec["verify"] = hooks.verify(npz, ds, expected_sha256=unit["sha256"], card=cards[unit["model"]])
        estimator = embeddings.make_fm_lr(npz, unit["sha256"], seed)
    else:
        estimator = DEFAULTS[unit["estimator_id"]](seed)
    probes = unit["probes"]
    result, prov = hooks.run_audit(ds, estimator, fit_scope=unit["fit_scope"], probes=probes, n_jobs=N_JOBS,
                                   record_fits=True, p6_cache_dir=p6_cache, progress=True, stream=hooks.stream)
    rec["harness"] = prov
    files = {REPORT: atomic_report(result, d / REPORT)}
    if kind == "classical":
        v1_rel = (V1_ROOT / unit["stem"] / unit["estimator_id"] / REPORT).as_posix()
        v1_sha = expect_sha256(repo / v1_rel, plan["v1_reports"][f"{unit['stem']}/{unit['estimator_id']}"],
                               "v1.0 classical report")
        cmp = compare_reports(json.loads((d / REPORT).read_text()), json.loads((repo / v1_rel).read_text()))
        rec["consistency"] = {"v1_report": v1_rel, "v1_sha256": v1_sha, **cmp}
        files["unit.json"] = atomic_write(d / "unit.json", _canonical(rec))
        if not cmp["passed"]:
            append_blocked(blocked, f"census-rule6:{unit['key_sha256']}:{files[REPORT]}",
                           _blocked_rule6(unit, cmp, files[REPORT], v1_rel, v1_sha))
            raise ConsistencyFailure(f"Rule 6: {unit['key']} differs from {v1_rel} at "
                                     f"{cmp['first_difference']['path']} ({cmp['first_difference']['rule']}); "
                                     "logged to BLOCKED.md")
    else:
        files["unit.json"] = atomic_write(d / "unit.json", _canonical(rec))
    _finish(out, unit, plan_sha, files)


def rule7_sweep(out: Path, plan: dict[str, Any], blocked: Path) -> list[dict[str, Any]]:
    """Rule 7 over every completed task row; idempotent BLOCKED.md entries. A NullCheck bug stops the census."""
    states: dict[str, dict[str, str]] = {}
    by_eid: dict[tuple[str, str], dict[str, Any]] = {}
    for u in plan["units"]:
        path = unit_dir(out, u) / REPORT
        if u["kind"] in ("classical", "fm") and (unit_dir(out, u) / "done.json").exists() and path.exists():
            states.setdefault(u["dataset_id"], {})[u["estimator_id"]] = load_report(path)["summary_state"]
            by_eid[(u["dataset_id"], u["estimator_id"])] = u
    cells = surprising_cells(states)
    for cell in cells:
        u = by_eid[(cell["dataset_id"], cell["estimator_id"])]
        report = load_report(unit_dir(out, u) / REPORT)
        audit, bug = hygiene_audit(report, json.loads((unit_dir(out, u) / "unit.json").read_text()))
        cell["hygiene_audit"], cell["nullcheck_bug"] = audit, bug
        append_blocked(blocked, f"census-rule7:{u['key_sha256']}", _blocked_rule7(cell, u, audit, bug))
        if bug:
            raise CensusStop(f"Rule 7: {u['key']}: NullCheck bug found ({bug}); logged to BLOCKED.md")
    return cells


def run_census(repo: Path, data_dir: Path, out: Path, hooks: Hooks, *, blocked: Path, p6_cache: Path,
               plan: dict[str, Any] | None = None) -> dict[str, Any]:
    """Lock -> pins/plan -> P7 -> units (dataset-major, resumable) -> Rule 7 -> aggregate. Returns census.json."""
    with census_lock(out):
        plan = build_plan(repo, data_dir) if plan is None else plan
        plan_sha = write_or_check_plan(out, plan)
        cards = p7_stage(plan, out, hooks.get)
        units = plan["units"]
        walls: list[float] = []
        for dsrec in plan["datasets"]:
            ds_units = [u for u in units if u["dataset_id"] == dsrec["dataset_id"]]
            todo = [u for u in ds_units if not unit_complete(out, u, plan_sha)]
            ds: AuditDataset | None = None
            if any(u["kind"] != "skipped" for u in todo):
                ds, built_id = hooks.build(repo / ds_units[0]["config"])
                have = hooks.container_sha256(ds)
                if built_id != dsrec["dataset_id"] or have != dsrec["container_sha256"]:
                    raise PinDrift(f"census pin drift: {ds_units[0]['config']} built {built_id} container {have}, "
                                   f"pinned {dsrec['dataset_id']} {dsrec['container_sha256']}")
            for u in todo:
                i = units.index(u) + 1
                remaining = sum(not unit_complete(out, v, plan_sha) for v in units)
                eta = f"ETA census {_hm(sum(walls) / len(walls) * remaining)}" if walls else "ETA census n/a"
                print(f"[census] unit {i}/{len(units)} {u['stem']} x {u['estimator_id']}"
                      f"{' (pooled P3)' if u['fit_scope'] == 'pooled' else ''} start ({eta})",
                      file=hooks.stream, flush=True)
                t0 = time.perf_counter()
                run_unit(u, ds, repo=repo, data_dir=data_dir, out=out, plan=plan, plan_sha=plan_sha, cards=cards,
                         hooks=hooks, p6_cache=p6_cache, blocked=blocked)
                walls.append(time.perf_counter() - t0)
                print(f"[census] unit {i}/{len(units)} done in {_hm(walls[-1])}", file=hooks.stream, flush=True)
                if u["kind"] == "fm":
                    rule7_sweep(out, plan, blocked)
            del ds
            embeddings._TABLES.clear()
            gc.collect()
        rule7_sweep(out, plan, blocked)
        return aggregate(out)


# --------------------------------------------------------------------------------------------- aggregation
def _get(d: Any, *keys: str) -> Any:
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _row(unit: dict[str, Any], report: dict[str, Any] | None, skipped: dict[str, Any] | None,
         p7: dict[str, Any] | None, unit_rec: dict[str, Any] | None, shas: dict[str, str]) -> dict[str, Any]:
    eid = unit["estimator_id"]
    label = unit["repo"] or eid
    p7cell = ({"state": p7["verdict"]["state"], "reason": p7["verdict"]["reason"],
               "rules": sorted({t["rule"] for t in p7["metrics"]["triggers"]}), "card_sha": unit["revision"]}
              if p7 is not None else {"state": "N/A", "reason": "no pretraining", "rules": [], "card_sha": None})
    row: dict[str, Any] = {"dataset_id": unit["dataset_id"], "tag": unit["tag"], "estimator_id": eid,
                           "label": label, "kind": unit["kind"], "unit": unit["key"], "p7": p7cell}
    if report is None:
        assert skipped is not None
        row.update(status=skipped["status"], skip_reason=skipped["reason"], summary_state=skipped["status"],
                   provenance={"skipped_json_sha256": unit["sha256"], "npz_sha256": None,
                               "card_sha": unit["revision"]})
        return row
    P = report["probes"]
    p3m, p5m, p6m = P["P3"]["metrics"], P["P5"]["metrics"], P["P6"]["metrics"]
    row.update(
        status="AUDITED", skip_reason=None, **{k: report["scopes"][k] for k in ("claim", "fit_scope", "label_scope")},
        n_subjects=report["dataset"]["n_subjects"], n_epochs=report["dataset"]["n_epochs"],
        headline={k: report["headline"].get(k) for k in ("score", "ci", "chance")},
        honest={"score": report["honest"]["honest"], "ci": report["honest"]["honest_ci"],
                "split": report["honest"]["honest_split"]},
        shortcut_tax_pp={"value": report["honest"]["gap_pp"], "ci": report["honest"]["gap_ci_pp"],
                         "state": P["P2"]["verdict"]["state"], "reason": P["P2"]["verdict"]["reason"]},
        probes={k: v["verdict"] for k, v in sorted(P.items())},
        p3={"state": P["P3"]["verdict"]["state"], "lookup_accuracy": p3m.get("lookup_accuracy"),
            "subject_id_accuracy": p3m.get("subject_id_accuracy"), "subject_id_chance": p3m.get("subject_id_chance"),
            "subject_id": p3m.get("subject_id")},
        p5={"state": P["P5"]["verdict"]["state"], "reason": P["P5"]["verdict"]["reason"], "score": p5m.get("score"),
            "p": p5m.get("p")},
        p6={"state": P["P6"]["verdict"]["state"], "families_absent": p6m.get("families_absent"),
            "families": {f: {k: v.get(k) for k in ("state", "score", "p")}
                         for f, v in sorted((p6m.get("families") or {}).items())}},
        summary_state=report["summary_state"], not_scored=report["not_scored"],
        provenance={"report_sha256": shas[REPORT], "unit_json_sha256": shas["unit.json"],
                    "npz_sha256": unit["sha256"], "card_sha": unit["revision"],
                    "p6_cache": [{"probe": e["probe"], "status": e["status"]}
                                 for e in _get(unit_rec, "harness", "p6_cache") or []]})
    return row


def _esfr_cell(out: dict[str, Any]) -> dict[str, Any]:
    e = out["esfr"]
    return {"value": e["value"], "ci": e["ci"], "reason": e["reason"], "identity_role": out["identity"]["role"],
            "fm_subject_id_accuracy": _get(out, "identity", "fm", "subject_id_accuracy"),
            "ref_subject_id_accuracy": _get(out, "identity", "ref", "subject_id_accuracy"),
            "chance": _get(out, "identity", "chance")}


def _na(reason: str) -> dict[str, Any]:
    return {"value": None, "ci": None, "reason": reason}


def _cell(row: dict[str, Any] | None, key: str) -> dict[str, Any]:
    if row is None:
        return _na("no such row")
    if row["status"] != "AUDITED":
        return {"label": row["label"], "tag": row["tag"], **_na(row["status"])}
    if key == "esfr_any":  # FH4: D-A from the task reports, D-B/D-C from the pooled diagnostic (never merged)
        key = "esfr" if row["tag"] == "D-A" else "esfr_pooled_diagnostic"
    c = row[key]
    v = c.get("value")
    return {"label": row["label"], "tag": row["tag"], "value": v, "ci": c.get("ci"),
            "reason": None if v is not None else (c.get("reason") or "no value")}


def _pair(a: dict[str, Any], b: dict[str, Any], what: str) -> dict[str, Any]:
    diff = a["value"] - b["value"] if a["value"] is not None and b["value"] is not None else None
    return {"a": a, "b": b, "difference_of_point_estimates": diff, "difference": what,
            "reason": None if diff is not None else "N/A cell (reported with its reason; nothing imputed)"}


def hypotheses(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """FH1-FH4 over the fixed cell sets: point estimates and their own locked CIs side by side, with the difference
    of point estimates. No label, threshold, overlap or significance statement (owner decision S2 = (a))."""
    by = {(r["dataset_id"], r["estimator_id"].split("@")[0].removeprefix("fm:")): r for r in rows}
    fh1: dict[str, Any] = {}
    for ds, spec in FH1.items():
        if spec is None:
            fh1[ds] = {"reason": "not evaluable: no P7-RED FM on this dataset"}
            continue
        red, greens = spec
        fh1[ds] = [_pair(_cell(by.get((ds, red)), "shortcut_tax_pp"), _cell(by.get((ds, g)), "shortcut_tax_pp"),
                         "RED - GREEN, pp") for g in greens]
    fh2 = {ds: [_pair(_cell(by.get((ds, m)), "shortcut_tax_pp"), _cell(by.get((ds, c)), "shortcut_tax_pp"),
                      f"FM - {c}, pp") for m in FM_ROSTER for c in CLASSICAL] for ds in DATASETS}
    fh3 = {m: [_pair(_cell(by.get((red, m)), "shortcut_tax_pp"), _cell(by.get((o, m)), "shortcut_tax_pp"),
                     f"{TAGS[red]} - {TAGS[o]}, pp (descriptive only: datasets differ in claim, paradigm, size)")
               for o in others] for m, (red, others) in FH3.items()}
    fh4 = {m: [_cell(by.get((ds, m)), "esfr_any") for ds in DATASETS] for m in FM_ROSTER}
    return {"reporting": "values only (owner decision S2 = (a))",
            "FH1": fh1, "FH2": fh2, "FH3": fh3, "FH4": fh4}


def aggregate(out: Path) -> dict[str, Any]:
    """census.json, census.md and census.svg from the completed unit JSONs only (recomputes nothing but esfr())."""
    plan = json.loads((out / "plan.json").read_text())
    plan_sha = embeddings.sha256_file(out / "plan.json")
    missing = [u["key"] for u in plan["units"] if not unit_complete(out, u, plan_sha)]
    if missing:
        raise CensusStop(f"aggregation needs every unit complete; incomplete: {missing}")
    p7 = {p.stem: json.loads(p.read_text()) for p in sorted((out / "units" / "_p7").glob("*.json"))}
    reports: dict[str, dict[str, Any]] = {}
    recs: dict[str, dict[str, Any]] = {}
    shas: dict[str, dict[str, str]] = {}
    for u in plan["units"]:
        d = unit_dir(out, u)
        shas[u["key"]] = json.loads((d / "done.json").read_text())["files"]
        if u["kind"] != "skipped":
            reports[u["key"]] = load_report(d / REPORT)
            recs[u["key"]] = json.loads((d / "unit.json").read_text())
    rows = []
    for u in plan["units"]:
        if u["kind"].startswith("pooled"):
            continue
        skipped = (json.loads((unit_dir(out, u) / "skipped.json").read_text()) if u["kind"] == "skipped" else None)
        card = p7[u["model"]]["p7"][u["dataset_id"]] if u["model"] else None
        rows.append(_row(u, reports.get(u["key"]), skipped, card, recs.get(u["key"]), shas[u["key"]]))
    pooled = {(u["dataset_id"], u["estimator_id"]): u for u in plan["units"] if u["kind"].startswith("pooled")}
    task = {(u["dataset_id"], u["estimator_id"]): u for u in plan["units"] if u["kind"] in ("classical", "fm")}
    for r in rows:
        ds, eid = r["dataset_id"], r["estimator_id"]
        if r["status"] != "AUDITED":
            r["esfr"] = r["esfr_pooled_diagnostic"] = _na(r["status"])
        elif eid == POOLED_REFERENCE:
            r["esfr"] = r["esfr_pooled_diagnostic"] = _na("reference (ESFR denominator, packet §1.3)")
        elif eid in CLASSICAL:
            r["esfr"] = r["esfr_pooled_diagnostic"] = _na("classical row; not in the FH4 cell set")
        else:
            tf, tr = reports[task[(ds, eid)]["key"]], reports[task[(ds, POOLED_REFERENCE)]["key"]]
            r["esfr"] = _esfr_cell(embeddings.esfr(tf, tr, tf, tr))
            if (ds, eid) in pooled:
                jf, jr = reports[pooled[(ds, eid)]["key"]], reports[pooled[(ds, POOLED_REFERENCE)]["key"]]
                r["esfr_pooled_diagnostic"] = _esfr_cell(embeddings.esfr(tf, tr, jf, jr))
            else:
                r["esfr_pooled_diagnostic"] = _na("no pooled run: the task reports already measure subject identity")
    states: dict[str, dict[str, str]] = {}
    for r in rows:
        if r["status"] == "AUDITED":
            states.setdefault(r["dataset_id"], {})[r["estimator_id"]] = r["summary_state"]
    census = {
        "schema": CENSUS_SCHEMA, "ticket": "NC-V2-001", "plan_sha256": plan_sha,
        "packet_sha256": plan["pins"]["packet"]["sha256"], "manifest_sha256": plan["pins"]["manifest"]["sha256"],
        "oracle": plan["pins"]["oracle"], "rows": rows,
        "pooled_identity_runs": [{"unit": u["key"], "dataset_id": u["dataset_id"], "estimator_id": u["estimator_id"],
                                  "role": POOLED_ROLE, "report_sha256": shas[u["key"]][REPORT]}
                                 for u in plan["units"] if u["kind"].startswith("pooled")],
        "consistency": [{"unit": u["key"], **{k: recs[u["key"]]["consistency"][k] for k in (
            "passed", "v1_report", "v1_sha256", "n_values_compared", "n_differences", "ignored")}}
                        for u in plan["units"] if u["kind"] == "classical"],
        "surprising_cells": surprising_cells(states),
        "hypotheses": hypotheses(rows),
        "p7_cards": {k: {f: v[f] for f in ("repo", "commit_sha", "readme_sha256", "fetched_utc")}
                     for k, v in p7.items()},
        "units": {u["key"]: {"kind": u["kind"], "files": shas[u["key"]], "npz_sha256": u["sha256"]}
                  for u in plan["units"]},
        "non_claims": [*NON_CLAIMS, *contamination.NON_CLAIMS_P7, embeddings.ESFR_NON_CLAIM,
                       "No new verdict is defined over the matrix: locked states, P7 and ESFR are shown side by side "
                       "(packet §6 rule 4). Census output names model repositories, never papers."],
        "ai_disclosure": AI_DISCLOSURE,
    }
    atomic_write(out / "census.json", _canonical(census))
    atomic_write(out / "census.md", render_md(census).encode())
    atomic_write(out / "census.svg", render_svg(census).encode())
    return census


# --------------------------------------------------------------------------------------------- rendering
def _f(v: Any, nd: int) -> str:
    return "N/A" if v is None or not math.isfinite(float(v)) else f"{float(v):.{nd}f}"


def _ci(v: Any, ci: Any, nd: int) -> str:
    if v is None:
        return "N/A"
    return f"{_f(v, nd)} [{_f(ci[0], nd)}, {_f(ci[1], nd)}]" if ci else _f(v, nd)


def p7_word(row: dict[str, Any]) -> str:
    p = row["p7"]
    if row["kind"] == "classical":
        return "P7: N/A (no pretraining)"
    return f"P7: {p['state']}" + (f" ({', '.join(p['rules'])})" if p["rules"] else "")


def _esfr_md(c: dict[str, Any]) -> str:
    return _ci(c["value"], c["ci"], 3) if c["value"] is not None else f"N/A ({c['reason']})"


def render_md(census: dict[str, Any]) -> str:
    """census.md, generated from census.json only."""
    L = ["# Module C census: the EEG shortcut tax (NC-V2-001)", "",
         f"Generated from `census.json` only. Plan SHA-256 `{census['plan_sha256']}`; signed packet SHA-256 "
         f"`{census['packet_sha256']}`; manifest `{census['manifest_sha256']}`.", "",
         "Every value is copied from a unit `nullcheck-report.json` or from `esfr()` over those reports. "
         "No new verdict is defined over the matrix. P7 is a separate panel and does not change the locked P1-P6 "
         "`summary_state`.", ""]
    for ds in DATASETS:
        rows = [r for r in census["rows"] if r["dataset_id"] == ds]
        a = next(r for r in rows if r["status"] == "AUDITED")
        L += [f"## {TAGS[ds]} `{ds}`: claim {a['claim']}, fit_scope {a['fit_scope']}, {a['n_subjects']} subjects, "
              f"{a['n_epochs']} epochs", "",
              "| Estimator (P7) | Headline [CI] | Honest [CI] | shortcut_tax_pp [CI] (P2) | P1 | P3 (lookup; "
              "subject-ID acc.) | P4 | P5 | P6 | ESFR | ESFR pooled diagnostic | summary_state |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            name = f"`{r['label']}` ({p7_word(r)})"
            if r["status"] != "AUDITED":
                cells = [f"{r['status']}: {r['skip_reason']}"] + [r["status"]] * 9 + [r["summary_state"]]
                L.append("| " + " | ".join([name, *cells]) + " |")
                continue
            p3 = r["p3"]
            p3txt = (f"{p3['state']} ({_f(p3['lookup_accuracy'], 3)}; {_f(p3['subject_id_accuracy'], 3)})"
                     if p3["subject_id_accuracy"] is not None else f"{p3['state']} ({p3['subject_id'] or 'N/A'})")
            p5 = r["p5"]
            p5txt = (f"{p5['state']} ({_f(p5['score'], 3)})" if p5["score"] is not None
                     else f"{p5['state']} ({p5['reason']})")
            tax = r["shortcut_tax_pp"]
            p6txt = "; ".join(f"{f} {v['state']} {_f(v['score'], 3)}" for f, v in r["p6"]["families"].items())
            L.append("| " + " | ".join([
                name, _ci(r["headline"]["score"], r["headline"]["ci"], 3),
                _ci(r["honest"]["score"], r["honest"]["ci"], 3),
                f"{_ci(tax['value'], tax['ci'], 1)} ({tax['state']})",
                r["probes"]["P1"]["state"], p3txt, r["probes"]["P4"]["state"], p5txt, p6txt or r["p6"]["state"],
                _esfr_md(r["esfr"]), _esfr_md(r["esfr_pooled_diagnostic"]), r["summary_state"]]) + " |")
        L.append("")
    L += ["## Provenance", "", "| Unit | Report SHA-256 | npz SHA-256 | Card SHA | P6 null cache |",
          "|---|---|---|---|---|"]
    for r in census["rows"]:
        pv = r["provenance"]
        cache = ", ".join(f"{e['probe']} {e['status']}" for e in pv.get("p6_cache", [])) or "n/a"
        L.append(f"| `{r['unit']}` | `{(pv.get('report_sha256') or 'n/a')[:12]}` | "
                 f"`{(pv.get('npz_sha256') or 'n/a')[:12]}` | `{(pv.get('card_sha') or 'n/a')[:12]}` | {cache} |")
    L += ["", f"Pooled identity runs ({POOLED_ROLE}): "
          + ", ".join(f"`{p['unit']}`" for p in census["pooled_identity_runs"]) + ".", "",
          "## Rule 6: classical consistency with v1.0", "",
          "| Unit | Passed | Values compared | Differences | v1.0 report |", "|---|---|---|---|---|"]
    L += [f"| `{c['unit']}` | {c['passed']} | {c['n_values_compared']} | {c['n_differences']} | `{c['v1_report']}` |"
          for c in census["consistency"]]
    L += ["", "## Rule 7: surprising cells", ""]
    L += [f"- {c['dataset_id']} x `{c['estimator_id']}`: summary_state {c['summary_state']} vs classical "
          f"{c['classical']} (BLOCKED.md)" for c in census["surprising_cells"]] or ["None."]
    h = census["hypotheses"]
    L += ["", "## Exploratory hypotheses (values only, owner decision S2 = (a))", "",
          "Each cell's point estimate with its own locked CI, and the difference of point estimates.", ""]

    def pair_line(p: dict[str, Any]) -> str:
        a, b = p["a"], p["b"]
        sa = _ci(a["value"], a["ci"], 1) if a["value"] is not None else f"N/A ({a['reason']})"
        sb = _ci(b["value"], b["ci"], 1) if b["value"] is not None else f"N/A ({b['reason']})"
        d = _f(p["difference_of_point_estimates"], 1) if p["difference_of_point_estimates"] is not None else "N/A"
        return (f"| `{a.get('label', '')}` {a.get('tag', '')} | {sa} | `{b.get('label', '')}` {b.get('tag', '')} "
                f"| {sb} | {d} ({p['difference']}) |")

    head = ["| A | A value [CI] | B | B value [CI] | A - B |", "|---|---|---|---|---|"]
    L += ["### FH1: shortcut_tax_pp, P7-RED vs P7-GREEN FMs on the same dataset", ""]
    for ds, v in h["FH1"].items():
        L += [f"{TAGS[ds]}: {v['reason']}", ""] if isinstance(v, dict) else [*head, *map(pair_line, v), ""]
    L += ["### FH2: shortcut_tax_pp, each FM vs the classical decoders", "", *head]
    L += [pair_line(p) for ds in DATASETS for p in h["FH2"][ds]]
    L += ["", "### FH3: shortcut_tax_pp within one FM across datasets (confounded by design; descriptive only)", "",
          *head, *[pair_line(p) for v in h["FH3"].values() for p in v]]
    L += ["", "### FH4: ESFR (D-A task reports; D-B and D-C pooled P3 diagnostic, never merged with D-A)", "",
          "| FM | D-A | D-B | D-C |", "|---|---|---|---|"]
    for m, cells in h["FH4"].items():
        L.append(f"| `braindecode/{m}` | " + " | ".join(
            _ci(c["value"], c["ci"], 3) if c["value"] is not None else f"N/A ({c['reason']})" for c in cells) + " |")
    L += ["", "## Non-claims", "", *[f"- {n}" for n in census["non_claims"]], "", f"> {census['ai_disclosure']}", ""]
    return "\n".join(L)


def render_svg(census: dict[str, Any]) -> str:
    """shortcut_tax_pp with its CI per estimator, one panel per dataset; P7 written next to every FM label."""
    with mpl.rc_context(STYLE):
        fig = Figure(figsize=(7.0, 2.4 * len(DATASETS)), layout="constrained")
        for k, ds in enumerate(DATASETS):
            ax = fig.add_subplot(len(DATASETS), 1, k + 1)
            rows = [r for r in census["rows"] if r["dataset_id"] == ds]
            ys = list(range(len(rows)))[::-1]
            for y, r in zip(ys, rows, strict=True):
                g = r.get("shortcut_tax_pp") or {}
                if r["status"] != "AUDITED" or g.get("value") is None:
                    why = r["status"] if r["status"] != "AUDITED" else f"N/A ({g.get('reason')})"
                    ax.text(0.01, y, why, va="center", ha="left", color=INK, fontsize=7,
                            transform=ax.get_yaxis_transform(),
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})
                    continue
                lo, hi = g["ci"] or (g["value"], g["value"])
                ax.plot([lo, hi], [y, y], color=HEADLINE, lw=1.2, solid_capstyle="round")
                ax.plot([g["value"]], [y], "o", color=HEADLINE, ms=4)
            ax.axvline(0, color=INK, lw=0.6)
            ax.set_ylim(-0.8, len(rows) - 0.2)
            ax.set_yticks(ys, [f"{r['label']}  [{p7_word(r)}]" for r in rows])
            a = next(r for r in rows if r["status"] == "AUDITED")
            ax.set_title(f"{TAGS[ds]} {ds} ({a['claim']}): shortcut_tax_pp = P2 gap_pp [paired CI]", loc="left")
            ax.set_xlabel("percentage points (naive headline - honest)")
        buf = io.StringIO()
        fig.savefig(buf, format="svg", metadata={"Date": None, "Creator": None, "Format": None, "Type": None})
    return buf.getvalue()
