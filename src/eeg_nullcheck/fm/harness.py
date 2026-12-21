"""v2 audit harness: dataset-level P6 null cache + live stderr progress (NC-V2-001, docs/V2_FM_PLAN.md §4).

No locked file is edited, patched or monkeypatched. `run_audit` repeats the steps of the locked
`probes.audit.audit()` (build_context -> compute_headline -> PROBES -> verdicts.summary -> AuditResult), with
one difference: the context's Engine is replaced by `CachingEngine`, a subclass that overrides only
`permutation_null`. Its nulls come from the locked module-level `engine._perm_one` (owner Q8), so they are
bit-identical to the locked engine's. A regression test pins `run_audit` to `audit()`.

P6 caching: P6's score, p and null do not depend on the user's estimator (only its verdict reads the headline).
The null of each P6 family is stored under a key over (dataset_sha256, split_hash, seed, n_perm) plus family,
locked-oracle hash and numeric-library versions (owner Q9). Every hit is verified: the stored pre-image must
equal the recomputed one, the stored checksum must match, and permutations k=0,1 are recomputed and must be
bit-identical. Any failure raises NullCacheCorrupt; a bad entry is never silently recomputed.

Progress goes to stderr only, never into the report JSON, so determinism is unaffected.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import NDArray

import eeg_nullcheck
from eeg_nullcheck import __version__
from eeg_nullcheck.config import LOCKED_CONFIG
from eeg_nullcheck.container import AuditDataset
from eeg_nullcheck.core import verdicts
from eeg_nullcheck.core.splits import Fold
from eeg_nullcheck.errors import NullCacheCorrupt
from eeg_nullcheck.probes.audit import NEEDS_HEADLINE, PROBES, build_context, compute_headline
from eeg_nullcheck.probes.engine import L1_CHUNK, Engine, FitEvent, FoldFeatures, Predictions, _perm_one
from eeg_nullcheck.probes.result import AuditResult, ProbeResult

PKG = Path(eeg_nullcheck.__file__).resolve().parent
CACHE_SCHEMA = "nullcheck-p6null/1"
VERIFY_K = 2  # permutations recomputed on every cache hit


# --------------------------------------------------------------------------------------------- hashing
def locked_files() -> list[Path]:
    """The 20 oracle files hash-locked in eval/LOCK.sha256, located inside the installed package."""
    return sorted([*PKG.glob("core/*.py"), PKG / "core" / "locked.yaml", *PKG.glob("probes/*.py"),
                   PKG / "container.py", PKG / "pipelines.py"])


def oracle_sha256() -> str:
    """SHA-256 over (relative path, SHA-256) of every locked file; works for pip installs, which ship no
    eval/LOCK.sha256."""
    h = hashlib.sha256()
    for p in locked_files():
        h.update(f"{p.relative_to(PKG).as_posix()}  {hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()


def numeric_versions() -> dict[str, str]:
    return {"eeg_nullcheck": __version__, "numpy": np.__version__, "scipy": version("scipy"),
            "scikit-learn": version("scikit-learn")}


def dataset_sha256(ds: AuditDataset) -> str:
    """SHA-256 over everything P6 and its permuter/scorer read: eeg, aux, y, subject/session/run, line_freq,
    label_scope. Streamed in L1_CHUNK epochs (no full copy)."""
    h = hashlib.sha256(b"nullcheck-p6-dataset/1\n")
    arrays = [("eeg", ds.eeg)] + [(f"aux/{k}", ds.aux[k]) for k in sorted(ds.aux)]
    for name, X in arrays:
        h.update(f"{name}|{tuple(X.shape)}|<f8\n".encode())
        for a in range(0, len(X), L1_CHUNK):
            h.update(np.ascontiguousarray(X[a:a + L1_CHUNK], dtype="<f8").data)
    y = np.asarray(ds.y)
    meta = {"y": [str(v) for v in y], "y_dtype": str(y.dtype),
            **{c: ds.meta[c].astype(str).tolist() for c in ("subject", "session", "run")},
            "line_freq": float(ds.line_freq), "label_scope": ds.label_scope}
    h.update(json.dumps(meta, sort_keys=True).encode())
    return h.hexdigest()


def split_hash(folds: Sequence[Fold], fit_scope: str) -> str:
    """SHA-256 over fit_scope and every fold's name, unit and train/test indices, in order."""
    h = hashlib.sha256(f"nullcheck-split/1|fit_scope={fit_scope}\n".encode())
    for f in folds:
        h.update(f"{f.name}|{f.unit}|{len(f.train)}|{len(f.test)}\n".encode())
        h.update(np.ascontiguousarray(f.train, dtype="<i8").data)
        h.update(np.ascontiguousarray(f.test, dtype="<i8").data)
    return h.hexdigest()


def cache_key(dataset: str, split: str, seed: int, n_perm: int, family: str,
              oracle: str | None = None, versions: dict[str, str] | None = None) -> tuple[str, str]:
    """(key, canonical pre-image JSON). Owner Q9: the specified 4-tuple plus family, oracle, versions."""
    pre = json.dumps({"schema": CACHE_SCHEMA, "dataset_sha256": dataset, "split_hash": split, "seed": int(seed),
                      "n_perm": int(n_perm), "family": family,
                      "oracle": oracle_sha256() if oracle is None else oracle,
                      "versions": numeric_versions() if versions is None else versions},
                     sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(pre.encode()).hexdigest(), pre


# --------------------------------------------------------------------------------------------- cache io
def write_entry(path: Path, null: NDArray[np.float64], n_warn: int, preimage: str) -> None:
    """Atomic write: tmp file, fsync, os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(null, dtype="<f8")
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        np.savez(fh, null=arr, n_warn=np.int64(n_warn), key_json=np.str_(preimage),
                 null_sha256=np.str_(hashlib.sha256(arr.data).hexdigest()))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_entry(path: Path, preimage: str, n_perm: int) -> tuple[NDArray[np.float64], int]:
    try:
        with np.load(path, allow_pickle=False) as z:
            null = np.array(z["null"], dtype="<f8")
            n_warn, stored_pre, stored_sha = int(z["n_warn"]), str(z["key_json"]), str(z["null_sha256"])
    except (OSError, KeyError, ValueError) as exc:
        raise NullCacheCorrupt(f"{path}: unreadable cache entry ({type(exc).__name__}: {exc})") from exc
    if stored_pre != preimage:
        raise NullCacheCorrupt(f"{path}: stored key pre-image differs from this run's")
    if null.shape != (n_perm,) or hashlib.sha256(np.ascontiguousarray(null).data).hexdigest() != stored_sha:
        raise NullCacheCorrupt(f"{path}: null values fail their checksum")
    return null, n_warn


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------------------------- progress
def _hms(seconds: float) -> str:
    s = round(seconds)
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s"


@dataclass
class Progress:
    """Live progress lines on a text stream (stderr by default); at most one tick line per `every_s`."""

    stream: TextIO = field(default_factory=lambda: sys.stderr)
    every_s: float = 5.0
    _t0: float = 0.0
    _last: float = 0.0

    def event(self, msg: str) -> None:
        print(f"[nullcheck {time.strftime('%H:%M:%S')}] {msg}", file=self.stream, flush=True)

    def start(self, probe: str, n: int, note: str = "") -> None:
        self._t0 = self._last = time.monotonic()
        self.event(f"{probe} permutations: {n}{note}")

    def tick(self, probe: str, i: int, n: int) -> None:
        now = time.monotonic()
        if i < n and now - self._last < self.every_s:
            return
        self._last = now
        el = now - self._t0
        rate = el / i
        self.event(f"{probe} perm {i}/{n}  elapsed {_hms(el)}  rate {rate:.2f} s/perm  ETA {_hms(rate * (n - i))}")


# --------------------------------------------------------------------------------------------- engine
@dataclass
class CachingEngine(Engine):
    """Locked Engine with one method overridden: permutation_null (P6 cache + progress)."""

    p6_cache_dir: Path | None = None
    dataset_sha256: str = ""
    fit_scope: str = ""
    progress: Progress | None = None
    perm_computed: dict[str, int] = field(default_factory=dict)
    p6_events: list[dict[str, Any]] = field(default_factory=list)

    def _compute(self, feats: list[FoldFeatures], tail: list[Any], n_epochs: int,
                 permute: Callable[[np.random.Generator], NDArray[Any]],
                 score: Callable[[NDArray[Any], Predictions], float], n: int, probe: str, note: str = ""
                 ) -> tuple[NDArray[np.float64], int]:
        """Same calls, arguments and reduction as the locked Engine.permutation_null, streamed in order."""
        trains = [ff.train for ff in feats]
        tests = [ff.test for ff in feats]
        tr_idx = [ff.fold.train for ff in feats]
        te_idx = [ff.fold.test for ff in feats]
        if self.progress is not None:
            self.progress.start(probe, n, note)
        results = []
        stream = Parallel(n_jobs=self.n_jobs, return_as="generator")(
            delayed(_perm_one)(k, self.seed, probe, permute, score, tail, trains, tests, tr_idx, te_idx, n_epochs)
            for k in range(n))
        for i, r in enumerate(stream, 1):
            results.append(r)
            if self.progress is not None:
                self.progress.tick(probe, i, n)
        self.perm_computed[probe] = self.perm_computed.get(probe, 0) + n
        null = np.array([r[0] for r in results], dtype=np.float64)
        return null, int(sum(r[1] for r in results))

    def permutation_null(self, feats: list[FoldFeatures], tail: list[Any], n_epochs: int,
                         permute: Callable[[np.random.Generator], NDArray[Any]],
                         score: Callable[[NDArray[Any], Predictions], float],
                         n_perm: int, probe: str) -> tuple[NDArray[np.float64], int]:
        if self.p6_cache_dir is None or not probe.startswith("P6/"):
            return self._compute(feats, tail, n_epochs, permute, score, n_perm, probe)
        family = probe.split("/", 1)[1]
        split = split_hash([ff.fold for ff in feats], self.fit_scope)
        key, pre = cache_key(self.dataset_sha256, split, self.seed, n_perm, family)
        path = self.p6_cache_dir / f"p6null_{key[:32]}.npz"
        event: dict[str, Any] = {"probe": probe, "key": key, "file": path.name, "n_perm": n_perm}
        if path.exists():
            null, n_warn = read_entry(path, pre, n_perm)
            k = min(VERIFY_K, n_perm)
            check, _ = self._compute(feats, tail, n_epochs, permute, score, k, probe, " (cache hit: verifying)")
            if check.tobytes() != null[:k].tobytes():
                raise NullCacheCorrupt(f"{path}: recomputed permutations 0..{k - 1} differ from the cached null")
            event.update(status="hit", file_sha256=_sha256_file(path), n_perm_computed=k)
        else:
            null, n_warn = self._compute(feats, tail, n_epochs, permute, score, n_perm, probe, " (cache miss)")
            write_entry(path, null, n_warn, pre)
            event.update(status="miss", file_sha256=_sha256_file(path), n_perm_computed=n_perm)
        self.p6_events.append(event)
        return null, n_warn


def fit_log_summary(events: Sequence[FitEvent]) -> list[dict[str, Any]]:
    """One line per logged fold fit (record_fits=True): row counts, train/test disjointness and index hashes.
    Permutation-null refits run in workers and are not logged (NC-31); they reuse these folds' index arrays."""
    out = []
    for e in events:
        fit, pred = np.asarray(e.fit_rows, dtype="<i8"), np.asarray(e.predict_rows, dtype="<i8")
        out.append({"probe": e.probe, "fold": e.fold, "n_fit": len(fit), "n_predict": len(pred),
                    "disjoint": not np.intersect1d(fit, pred).size,
                    "fit_rows_sha256": hashlib.sha256(np.ascontiguousarray(fit).data).hexdigest(),
                    "predict_rows_sha256": hashlib.sha256(np.ascontiguousarray(pred).data).hexdigest()})
    return out


# --------------------------------------------------------------------------------------------- audit
def run_audit(ds: AuditDataset, estimator: Any = None, cv: Any = None, claim: str = "auto",
              fit_scope: str = "auto", n_permutations: int | None = None, random_state: int | None = None,
              probes: str | Sequence[str] = "all", n_jobs: int = 1, cache_dir: str | Path | None = None,
              record_fits: bool = False, p6_cache_dir: str | Path | None = None, progress: bool = True,
              stream: TextIO | None = None) -> tuple[AuditResult, dict[str, Any]]:
    """Locked `audit()` with a P6 null cache and live progress. Returns (AuditResult, v2 provenance).

    The AuditResult equals locked `audit()`'s for the same arguments (tested). Cache hits/misses, keys and
    hashes go only into the returned provenance dict, never into the locked report schema.
    """
    ctx, deviations = build_context(ds, estimator, cv, claim, fit_scope, n_permutations, random_state,
                                    n_jobs, cache_dir, record_fits)
    prog = Progress(stream if stream is not None else sys.stderr) if progress else None
    base = ctx.engine
    cache = Path(p6_cache_dir) if p6_cache_dir is not None else None
    dsha = dataset_sha256(ds) if cache is not None else ""
    engine = CachingEngine(seed=base.seed, n_jobs=base.n_jobs, cache_dir=base.cache_dir,
                           record_fits=base.record_fits, p6_cache_dir=cache, dataset_sha256=dsha,
                           fit_scope=ctx.fit_scope, progress=prog)
    ctx.engine = engine
    wanted = list(PROBES) if probes == "all" else list(probes)
    unknown = [p for p in wanted if p not in PROBES]
    if unknown:
        raise ValueError(f"unknown probes {unknown}; choose from {list(PROBES)}")
    t_all = time.perf_counter()
    headline: dict[str, Any] = {}
    if NEEDS_HEADLINE & set(wanted):
        if prog is not None:
            prog.event("headline: fitting the estimator under the user split")
        headline = compute_headline(ctx)
    results: dict[str, ProbeResult] = {}
    for name in wanted:
        if prog is not None:
            prog.event(f"{name} start")
        results[name] = PROBES[name](ctx)
        if prog is not None:
            prog.event(f"{name} done: {results[name].verdict.state.value} in {_hms(results[name].runtime_s)}")
    state, not_scored = verdicts.summary({k: r.verdict for k, r in results.items()})
    honest = dict(results["P2"].metrics) if "P2" in results else {}
    result = AuditResult(
        dataset=ds.summary(), provenance=ds.provenance,
        scopes={"label_scope": ctx.label_scope, "claim": ctx.claim, "fit_scope": ctx.fit_scope},
        estimator=repr(ctx.estimator), user_split=ctx.user_split_name, headline=headline,
        honest={k: honest.get(k) for k in ("honest", "honest_ci", "gap_pp", "gap_ci_pp", "honest_split")},
        probes=results, summary_state=state, not_scored=not_scored,
        oracle={"locked_config_sha256": hashlib.sha256(LOCKED_CONFIG.read_bytes()).hexdigest(),
                "seed": ctx.seed, "n_perm_estimator": ctx.n_perm_estimator, "n_perm_cheap": ctx.n_perm_cheap,
                "bootstrap_b": ctx.bootstrap_b, "version": __version__,
                "python": platform.python_version(), "n_jobs": n_jobs},
        deviations=deviations,
    )
    provenance = {"schema": "nullcheck-v2-harness/1", "oracle_sha256": oracle_sha256(),
                  "versions": numeric_versions(), "dataset_sha256": dsha or None,
                  "p6_cache_dir": str(cache) if cache is not None else None, "p6_cache": engine.p6_events,
                  "perm_computed": dict(engine.perm_computed), "wall_s": time.perf_counter() - t_all}
    if record_fits:
        provenance["fit_log"] = fit_log_summary(engine.fit_log)
    return result, provenance
