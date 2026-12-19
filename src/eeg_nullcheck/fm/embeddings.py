"""Module B: frozen foundation-model embeddings through the locked P1-P6 (NC-V2-001, docs/V2_FM_PLAN.md §3).

Three steps, two environments:

1. ``export_container(ds, out_dir, dataset_id)`` (this package): writes the audited container's EEG bytes and their
   per-epoch SHA-256 digests. No labels and no subject ids leave the machine.
2. ``scripts/extract_fm_embeddings.py`` (GPU host with torch + braindecode): one embedding row per exported epoch,
   written as ``<name>.npz`` plus ``<name>.npz.sha256``.
3. ``audit_frozen()`` (this package): ``verify()`` first, uncaught, then the v2 harness (locked P1-P6 semantics) on
   ``make_fm_lr()``. Locked P5 turns any estimator exception into SKIPPED (p5_prestim.py), so every provenance
   check runs before the first probe and raises ``EmbeddingProvenanceError`` (NC-E016).

``esfr()`` is the Embedding Subject-Fingerprinting Ratio: a context metric with no threshold and no verdict (Q7).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import yaml
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from eeg_nullcheck import __version__
from eeg_nullcheck.config import locked
from eeg_nullcheck.container import AuditDataset
from eeg_nullcheck.core.stats import make_rng, subject_bootstrap
from eeg_nullcheck.errors import EmbeddingProvenanceError
from eeg_nullcheck.fm.contamination import CardFacts, canonical_ids
from eeg_nullcheck.fm.harness import dataset_sha256, run_audit
from eeg_nullcheck.pipelines import make_lr
from eeg_nullcheck.probes.engine import L1_CHUNK, aligned
from eeg_nullcheck.probes.result import AuditResult

EXPORT_SCHEMA = "nullcheck-fm-export/1"
NPZ_SCHEMA = "nullcheck-fm-embeddings/1"
CONTAINER_SCHEMA = "nullcheck-fm-container/1"
ESFR_SCHEMA = "nullcheck-esfr/1"
NPZ_KEYS = frozenset({"embeddings", "epoch_sha256", "pre_embeddings", "pre_sha256", "provenance"})
EMBEDDING_DTYPES = (np.dtype("<f4"), np.dtype("<f8"))
DIGEST = np.dtype("S32")
MODEL_KINDS = ("hf", "reference")
ESFR_NON_CLAIM = ("Context only (owner Q7): no threshold and no verdict. ESFR compares how much subject identity a "
                  "linear model reads from the frozen embedding versus from log-PSD features under the same split; it "
                  "does not say that the embedding encodes identity for any other model or task.")
POOLED_ROLE = ("pooled representation diagnostic (owner Q6): a P3-only run with fit_scope='pooled'; it is never "
               "the within-subject headline")


# --------------------------------------------------------------------------------------------- hashing
def _fail(check: str, detail: str) -> EmbeddingProvenanceError:
    return EmbeddingProvenanceError(f"frozen-embedding check '{check}' failed: {detail}")


def epoch_digest(x: NDArray[Any]) -> bytes:
    """SHA-256 of one epoch's little-endian float64 bytes (C order)."""
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").data).digest()


def epoch_digests(arr: NDArray[Any], rows: NDArray[np.int64] | None = None) -> NDArray[np.bytes_]:
    """|S32 digests of arr[i] for every i (or for i in rows), without copying arr."""
    idx = np.arange(len(arr)) if rows is None else rows
    out = np.empty(len(idx), dtype=DIGEST)
    raw = out.view(np.uint8).reshape(len(idx), 32)
    for k, i in enumerate(idx.tolist()):
        raw[k] = np.frombuffer(epoch_digest(arr[i]), dtype=np.uint8)
    return out


def _raw(d: NDArray[np.bytes_]) -> NDArray[np.uint8]:
    """The 32 raw bytes of each digest (numpy drops trailing NULs from S32 scalars; this view does not)."""
    return np.ascontiguousarray(d).view(np.uint8).reshape(len(d), 32)


def pre_rows(ds: AuditDataset) -> NDArray[np.int64]:
    """Indices of epochs with a valid P5 window, in the order locked P5 reads them."""
    if ds.eeg_pre is None or ds.pre_valid is None:
        return np.zeros(0, dtype=np.int64)
    return np.flatnonzero(ds.pre_valid).astype(np.int64)


def container_sha256(ds: AuditDataset, task: NDArray[np.bytes_] | None = None,
                     pre: NDArray[np.bytes_] | None = None) -> str:
    """Identity of the audited container as frozen embeddings see it: the v2 dataset hash (eeg, aux, y,
    subject/session/run, line_freq, label_scope), channel names, sfreq, the task digests, the valid-window mask
    and the P5 digests."""
    task = epoch_digests(ds.eeg) if task is None else task
    h = hashlib.sha256(f"{CONTAINER_SCHEMA}\n".encode())
    h.update(dataset_sha256(ds).encode())
    h.update(json.dumps({"ch_names": list(ds.ch_names), "sfreq": float(ds.sfreq), "n_epochs": len(ds.eeg)},
                        sort_keys=True).encode())
    h.update(_raw(task).tobytes())
    if ds.eeg_pre is None or ds.pre_valid is None:
        h.update(b"no-pre")
    else:
        rows = pre_rows(ds)
        pre = epoch_digests(ds.eeg_pre, rows) if pre is None else pre
        h.update(np.packbits(np.asarray(ds.pre_valid, dtype=bool)).tobytes())
        h.update(_raw(pre).tobytes())
    return h.hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def read_sidecar(npz_path: str | Path) -> str:
    """The SHA-256 in '<npz>.sha256' ('<hex>  <file name>')."""
    side = Path(f"{npz_path}.sha256")
    if not side.is_file():
        raise _fail("sidecar", f"{side} is missing")
    parts = side.read_text().split()
    if len(parts) != 2 or parts[1] != Path(npz_path).name or len(parts[0]) != 64:
        raise _fail("sidecar", f"{side} is not '<sha256>  {Path(npz_path).name}'")
    return parts[0]


# --------------------------------------------------------------------------------------------- export
def export_container(ds: AuditDataset, out_dir: str | Path, dataset_id: str) -> dict[str, Any]:
    """Write the container's EEG for the extractor (docs/V2_FM_PLAN.md §3.2). Refuses an existing directory.

    eeg.npy (n, n_eeg, n_task) <f8 and epoch_sha256.npy; with P5 windows also pre_index.npy (valid epochs),
    eeg_pre.npy (valid windows only, so the extractor never reads NaN) and pre_sha256.npy; export.json last.
    """
    if dataset_id not in canonical_ids():
        raise ValueError(f"dataset_id {dataset_id!r} is not a canonical id of fm/aliases.yaml {canonical_ids()}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    task = epoch_digests(ds.eeg)
    np.save(out / "eeg.npy", np.ascontiguousarray(ds.eeg, dtype="<f8"))
    np.save(out / "epoch_sha256.npy", task)
    rows = pre_rows(ds)
    pre: NDArray[np.bytes_] | None = None
    n_pre_samples: int | None = None
    if ds.eeg_pre is not None and ds.pre_valid is not None:
        pre = epoch_digests(ds.eeg_pre, rows)
        n_pre_samples = int(ds.eeg_pre.shape[-1])
        mm = np.lib.format.open_memmap(out / "eeg_pre.npy", mode="w+", dtype="<f8",
                                       shape=(len(rows), *ds.eeg_pre.shape[1:]))
        for a in range(0, len(rows), L1_CHUNK):
            mm[a:a + L1_CHUNK] = ds.eeg_pre[rows[a:a + L1_CHUNK]]
        mm.flush()
        del mm
        np.save(out / "pre_index.npy", rows)
        np.save(out / "pre_sha256.npy", pre)
    files = sorted(p.name for p in out.glob("*.npy"))
    meta = {
        "schema": EXPORT_SCHEMA, "dataset_id": dataset_id, "container_sha256": container_sha256(ds, task, pre),
        "n_epochs": len(ds.eeg), "n_eeg": int(ds.eeg.shape[1]), "n_task_samples": int(ds.eeg.shape[-1]),
        "n_pre_samples": n_pre_samples, "n_pre_valid": len(rows), "ch_names": list(ds.ch_names),
        "sfreq": float(ds.sfreq), "line_freq": float(ds.line_freq), "units": "V",
        "files": {name: sha256_file(out / name) for name in files},
        "dataset_provenance": ds.provenance, "nullcheck_version": __version__,
        "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    (out / "export.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return meta


# --------------------------------------------------------------------------------------------- npz
@dataclass(frozen=True)
class FrozenTable:
    """A loaded embedding file; arrays are read-only float64."""

    sha256: str
    embeddings: NDArray[np.float64]
    epoch_sha256: NDArray[np.bytes_]
    pre_embeddings: NDArray[np.float64]
    pre_sha256: NDArray[np.bytes_]
    provenance: dict[str, Any]
    task_index: dict[bytes, int] = field(repr=False)
    pre_index: dict[bytes, int] = field(repr=False)
    n_duplicate_task: int = 0
    n_duplicate_pre: int = 0

    @property
    def pre_supported(self) -> bool:
        return bool(self.provenance["pre_window"]["supported"])


def _index(d: NDArray[np.bytes_]) -> tuple[dict[bytes, int], int]:
    out: dict[bytes, int] = {}
    for i, row in enumerate(_raw(d)):
        out.setdefault(row.tobytes(), i)
    return out, len(d) - len(out)


def write_npz(path: str | Path, embeddings: NDArray[Any], epoch_sha256: NDArray[np.bytes_],
              pre_embeddings: NDArray[Any], pre_sha256: NDArray[np.bytes_], provenance: dict[str, Any]) -> str:
    """Write the §3.3 npz (np.savez, uncompressed, no object arrays) and its '.sha256' sidecar; return the SHA-256.
    scripts/extract_fm_embeddings.py keeps its own copy of this writer (it runs without this package)."""
    p = Path(path)
    with open(p, "wb") as f:
        np.savez(f, embeddings=embeddings, epoch_sha256=np.asarray(epoch_sha256, dtype=DIGEST),
                 pre_embeddings=pre_embeddings, pre_sha256=np.asarray(pre_sha256, dtype=DIGEST),
                 provenance=np.array(json.dumps(provenance, sort_keys=True)))
    sha = sha256_file(p)
    Path(f"{p}.sha256").write_text(f"{sha}  {p.name}\n")
    return sha


def load_embeddings(path: str | Path, expected_sha256: str) -> FrozenTable:
    """Load and format-check an embedding npz whose SHA-256 must equal expected_sha256 (NC-E016)."""
    p = Path(path)
    if not p.is_file():
        raise _fail("npz file", f"{p} is missing")
    sha = sha256_file(p)
    if sha != expected_sha256:
        raise _fail("npz SHA-256", f"{p.name} is {sha}, expected {expected_sha256}")
    with np.load(p, allow_pickle=False) as z:
        if set(z.files) != NPZ_KEYS:
            raise _fail("npz keys", f"{sorted(z.files)} != {sorted(NPZ_KEYS)}")
        emb, dig = z["embeddings"], z["epoch_sha256"]
        pre_emb, pre_dig = z["pre_embeddings"], z["pre_sha256"]
        prov_raw = z["provenance"]
    if prov_raw.shape != () or prov_raw.dtype.kind != "U":
        raise _fail("provenance", "must be a 0-d unicode JSON string")
    prov = json.loads(str(prov_raw))
    if prov.get("schema") != NPZ_SCHEMA:
        raise _fail("provenance schema", f"{prov.get('schema')!r} != {NPZ_SCHEMA!r}")
    for name, a in (("embeddings", emb), ("pre_embeddings", pre_emb)):
        if a.dtype not in EMBEDDING_DTYPES or a.ndim != 2:
            raise _fail(name, f"dtype {a.dtype} ndim {a.ndim}; need 2-D <f4 or <f8")
        if not np.isfinite(a).all():
            raise _fail(name, f"{int((~np.isfinite(a)).sum())} non-finite values")
    for name, d, a in (("epoch_sha256", dig, emb), ("pre_sha256", pre_dig, pre_emb)):
        if d.dtype != DIGEST or d.shape != (len(a),):
            raise _fail(name, f"dtype {d.dtype} shape {d.shape}; need |S32 ({len(a)},)")
    if pre_emb.shape[1] != emb.shape[1] and len(pre_emb):
        raise _fail("pre_embeddings", f"width {pre_emb.shape[1]} != {emb.shape[1]}")
    pw = prov.get("pre_window")
    if not isinstance(pw, dict) or not isinstance(pw.get("supported"), bool):
        raise _fail("pre_window", "provenance.pre_window.supported must be a bool")
    if not pw["supported"] and (len(pre_emb) or not pw.get("reason")):
        raise _fail("pre_window", "unsupported pre windows need an empty table and a reason")
    task_index, dup_task = _index(dig)
    pre_index, dup_pre = _index(pre_dig)
    e64, p64 = np.asarray(emb, dtype=np.float64), np.asarray(pre_emb, dtype=np.float64)
    for a in (e64, p64):
        a.setflags(write=False)
    return FrozenTable(sha, e64, dig, p64, pre_dig, prov, task_index, pre_index, dup_task, dup_pre)


# --------------------------------------------------------------------------------------------- verify
MODELS_YAML = Path(__file__).with_name("models.yaml")


def channel_synonyms() -> dict[str, str]:
    """The owner-Q16 IFCN 1991 10-20 synonym map of models.yaml (the only renaming the extractor may apply)."""
    return {str(k): str(v) for k, v in yaml.safe_load(MODELS_YAML.read_text())["channel_synonyms"].items()}


def check_channels(channels: dict[str, Any], ch_names: list[str]) -> dict[str, str]:
    """A model file's channel block against the audited container: every recording name it used exists, and every
    rename is an owner-Q16 synonym pair (NC-E016 otherwise). Returns the renames."""
    syn = {k.upper(): v.upper() for k, v in channel_synonyms().items()}
    have = {n.upper() for n in ch_names}
    used = channels.get("recording_names")
    if not isinstance(used, list) or not used or any(str(n).upper() not in have for n in used):
        raise _fail("channels.recording_names", f"{used!r} are not all channels of the audited container")
    renamed = channels.get("renamed")
    if not isinstance(renamed, dict):
        raise _fail("channels.renamed", "missing")
    for old, new in renamed.items():
        if syn.get(str(old).upper()) != str(new).upper() or str(old).upper() not in have:
            raise _fail("channels.renamed", f"{old!r} -> {new!r} is not one of the IFCN 1991 synonyms {syn}")
    return {str(k): str(v) for k, v in renamed.items()}


def check_model(model: dict[str, Any], card: CardFacts | None) -> dict[str, Any]:
    """The npz's model block against the P7 card used in the same run (NC-E016 on any difference)."""
    kind = model.get("kind")
    if kind not in MODEL_KINDS:
        raise _fail("model kind", f"{kind!r} not in {MODEL_KINDS}")
    if kind == "reference":
        if card is not None:
            raise _fail("model card", "a reference-feature file has no model card, but one was given")
        return {"kind": kind, "pipeline": model.get("pipeline")}
    if card is None:
        raise _fail("model card", f"{model.get('hf_repo')} needs its P7 card, none was given")
    want = {"hf_repo": card.repo, "hf_commit_sha": card.commit_sha, "card_readme_sha256": card.readme_sha256,
            "braindecode_card_datasets": list(card.datasets)}
    for key, value in want.items():
        if model.get(key) != value:
            raise _fail(f"model.{key}", f"npz has {model.get(key)!r}, the P7 card has {value!r}")
    return {"kind": kind, **want}


def verify(npz_path: str | Path, ds: AuditDataset, *, expected_sha256: str,
           card: CardFacts | None) -> dict[str, Any]:
    """Every NC-E016 check, before any probe: file SHA-256 and format, container identity, epoch-for-epoch task
    digests, P5 digests (when the model accepted the windows), and the model card. Returns what was checked."""
    t = load_embeddings(npz_path, expected_sha256)
    c = t.provenance.get("container", {})
    task = epoch_digests(ds.eeg)
    rows = pre_rows(ds)
    pre = epoch_digests(ds.eeg_pre, rows) if ds.eeg_pre is not None else np.zeros(0, dtype=DIGEST)
    for key, have in (("n_epochs", len(ds.eeg)), ("ch_names", list(ds.ch_names)),
                      ("n_task_samples", int(ds.eeg.shape[-1])), ("n_pre_valid", len(rows))):
        if c.get(key) != have:
            raise _fail(f"container.{key}", f"npz has {c.get(key)!r}, the audited container has {have!r}")
    csha = container_sha256(ds, task, pre if ds.eeg_pre is not None else None)
    if c.get("container_sha256") != csha:
        raise _fail("container_sha256", f"npz has {c.get('container_sha256')}, the audited container is {csha}")
    if len(t.epoch_sha256) != len(task):
        raise _fail("epoch_sha256", f"{len(t.epoch_sha256)} rows for {len(task)} epochs")
    bad = np.flatnonzero((_raw(t.epoch_sha256) != _raw(task)).any(axis=1))
    if len(bad):
        raise _fail("epoch_sha256", f"{len(bad)} epochs differ, first at epoch {int(bad[0])}")
    if t.pre_supported:
        if len(t.pre_sha256) != len(pre):
            raise _fail("pre_sha256", f"{len(t.pre_sha256)} rows for {len(pre)} valid P5 windows")
        bad = np.flatnonzero((_raw(t.pre_sha256) != _raw(pre)).any(axis=1))
        if len(bad):
            raise _fail("pre_sha256", f"{len(bad)} P5 windows differ, first at valid window {int(bad[0])}")
    model = check_model(t.provenance.get("model", {}), card)
    renamed = check_channels(t.provenance.get("channels", {}), list(ds.ch_names)) if model["kind"] == "hf" else {}
    return {"npz": Path(npz_path).name, "npz_sha256": t.sha256, "container_sha256": csha,
            "n_epochs": len(task), "n_pre_valid": len(pre), "pre_window": t.provenance["pre_window"],
            "embedding_dim": int(t.embeddings.shape[1]), "embedding_dtype": t.provenance.get("embedding_dtype"),
            "duplicate_task_digests": t.n_duplicate_task, "duplicate_pre_digests": t.n_duplicate_pre,
            "model": model, "channels_renamed": renamed,
            "checks": ["npz SHA-256", "npz format", "container", "container_sha256", "epoch_sha256",
                       "pre_sha256" if t.pre_supported else "pre_window unsupported (P5 will be SKIPPED)",
                       *(["model card", "channels"] if model["kind"] == "hf" else ["reference features (no card)"])]}


# --------------------------------------------------------------------------------------------- estimator
_TABLES: dict[str, FrozenTable] = {}


def _table(path: str, sha: str) -> FrozenTable:
    t = _TABLES.get(sha)
    if t is None:
        t = _TABLES[sha] = load_embeddings(path, sha)
    return t


class FrozenEmbedding(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Looks up each epoch's frozen embedding by the SHA-256 of its float64 bytes. fit is a no-op.

    The table is loaded once per npz SHA-256 and shared by every clone. A lookup miss raises ValueError: after
    verify() a task-window miss cannot happen, and a P5 window on a model that rejected them reports SKIPPED.
    """

    def __init__(self, npz_path: str = "", npz_sha256: str = "") -> None:
        self.npz_path = npz_path
        self.npz_sha256 = npz_sha256

    def fit(self, X: NDArray[np.float64], y: Any = None) -> FrozenEmbedding:
        return self

    def transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        t = _table(self.npz_path, self.npz_sha256)
        X = np.asarray(X)
        c = t.provenance["container"]
        if X.ndim != 3:
            raise ValueError(f"FrozenEmbedding expects epochs (n, channels, samples), got shape {X.shape}")
        if X.shape[-1] == c["n_task_samples"]:
            index, table = t.task_index, t.embeddings
        elif X.shape[-1] == c.get("n_pre_samples"):
            if not t.pre_supported:
                raise ValueError(f"no frozen embeddings for pre-cue windows: {t.provenance['pre_window']['reason']}")
            index, table = t.pre_index, t.pre_embeddings
        else:
            raise ValueError(f"no frozen embeddings for {X.shape[-1]}-sample windows")
        rows = np.empty(len(X), dtype=np.int64)
        for i in range(len(X)):
            j = index.get(epoch_digest(X[i]))
            if j is None:
                raise ValueError(f"epoch {i} is not in embedding file {self.npz_sha256[:12]} (run verify() first)")
            rows[i] = j
        return aligned(table[rows])  # type: ignore[no-any-return]


def make_fm_lr(npz_path: str | Path, npz_sha256: str, seed: int | None = None) -> Pipeline:
    """Linear probe on frozen features: FrozenEmbedding -> StandardScaler -> the locked LogisticRegression."""
    s = int(locked()["seed"]) if seed is None else seed
    return make_pipeline(FrozenEmbedding(str(npz_path), npz_sha256), StandardScaler(), make_lr(s))


# --------------------------------------------------------------------------------------------- audit
@dataclass
class FrozenAudit:
    verification: dict[str, Any]
    report: AuditResult
    provenance: dict[str, Any]
    identity: AuditResult  # the report whose P3 carries subject-ID accuracy (pooled P3-only run when needed)


def identity_report(ds: AuditDataset, estimator: Any, task_report: AuditResult, **run_kw: Any) -> AuditResult:
    """task_report itself when its P3 measured subject-ID accuracy (e.g. D-A), else the owner-Q6 diagnostic: a
    P3-only v2-harness run with fit_scope='pooled' (D-B/D-C, whose auto scope is per-subject)."""
    p3 = task_report.probes.get("P3")
    if p3 is not None and "subject_id_accuracy" in p3.metrics:
        return task_report
    if ds.meta["subject"].nunique() < 2:  # subject identity needs two subjects; ESFR then reports N/A
        return task_report
    result, _ = run_audit(ds, estimator, fit_scope="pooled", probes=["P3"], **run_kw)
    return result


def audit_frozen(ds: AuditDataset, npz_path: str | Path, *, card: CardFacts | None,
                 expected_sha256: str | None = None, n_jobs: int = 1, p6_cache_dir: str | Path | None = None,
                 progress: bool = True, stream: TextIO | None = None) -> FrozenAudit:
    """verify() (NC-E016, uncaught) -> v2 harness on make_fm_lr -> identity report for ESFR."""
    sha = read_sidecar(npz_path) if expected_sha256 is None else expected_sha256
    checked = verify(npz_path, ds, expected_sha256=sha, card=card)
    est = make_fm_lr(npz_path, sha)
    run_kw: dict[str, Any] = {"n_jobs": n_jobs, "progress": progress, "stream": stream}
    report, prov = run_audit(ds, est, p6_cache_dir=p6_cache_dir, **run_kw)
    ident = identity_report(ds, est, report, **run_kw)
    return FrozenAudit(checked, report, {**prov, "frozen_embeddings": checked}, ident)


# --------------------------------------------------------------------------------------------- ESFR
def _as_dict(r: AuditResult | dict[str, Any]) -> dict[str, Any]:
    return r.to_dict() if isinstance(r, AuditResult) else r


def _same(a: dict[str, Any], b: dict[str, Any], what: str) -> None:
    for key in ("dataset", "user_split", "scopes"):
        if a[key] != b[key]:
            raise ValueError(f"ESFR: the {what} reports differ in {key}")
    if a["oracle"]["seed"] != b["oracle"]["seed"]:
        raise ValueError(f"ESFR: the {what} reports differ in seed")


def _subject_counts(m: dict[str, Any]) -> tuple[list[str], NDArray[np.int64], NDArray[np.int64]]:
    conf = m["subject_confusion"]
    counts = np.asarray(conf["counts"], dtype=np.int64)
    return [str(s) for s in conf["subjects"]], np.diag(counts).copy(), counts.sum(axis=1)


def esfr(task_fm: AuditResult | dict[str, Any], task_ref: AuditResult | dict[str, Any],
         id_fm: AuditResult | dict[str, Any], id_ref: AuditResult | dict[str, Any]) -> dict[str, Any]:
    """ESFR = (A_id(FM) - c_id) / (A_id(ref) - c_id), with paired subject-bootstrap CIs (docs/V2_FM_PLAN.md §3.5).

    task_*: full audits (their headline is the task accuracy, under the auto scope). id_*: the reports whose P3
    carries subject-ID accuracy (identity_report). ref = psd-lr. N/A when A_id(ref) - c_id <= near_chance_delta.
    """
    tf, tr, jf, jr = (_as_dict(r) for r in (task_fm, task_ref, id_fm, id_ref))
    _same(tf, tr, "task")
    _same(jf, jr, "identity")
    if tf["dataset"] != jf["dataset"] or tf["oracle"]["seed"] != jf["oracle"]["seed"]:
        raise ValueError("ESFR: the task and identity reports are not from the same dataset and seed")
    cfg = locked()
    delta = float(cfg["verdicts"]["near_chance_delta"])
    ci = (float(cfg["stats"]["ci"][0]), float(cfg["stats"]["ci"][1]))
    b, seed = int(jf["oracle"]["bootstrap_b"]), int(jf["oracle"]["seed"])
    task_scope, id_scope = tf["scopes"]["fit_scope"], jf["scopes"]["fit_scope"]
    out: dict[str, Any] = {
        "schema": ESFR_SCHEMA, "dataset": tf["dataset"], "seed": seed,
        "task": {"fit_scope": task_scope, "user_split": tf["user_split"], "chance": tf["headline"].get("chance"),
                 "fm": {"accuracy": tf["headline"].get("score"), "ci": tf["headline"].get("ci")},
                 "ref": {"accuracy": tr["headline"].get("score"), "ci": tr["headline"].get("ci")}},
        "identity": {"fit_scope": id_scope, "user_split": jf["user_split"],
                     "role": "same split as the task headline" if id_scope == task_scope else POOLED_ROLE},
        "esfr": {"value": None, "ci": None, "reason": None, "bootstrap_b": b, "near_chance_delta": delta},
        "non_claims": ESFR_NON_CLAIM,
    }
    mf, mr = jf["probes"]["P3"]["metrics"], jr["probes"]["P3"]["metrics"]
    for name, m in (("FM", mf), ("reference", mr)):
        if "subject_id_accuracy" not in m:
            out["esfr"]["reason"] = f"{name} P3 has no subject-ID accuracy: {m.get('subject_id', 'not measured')}"
            return out
    c = float(mf["subject_id_chance"])
    if c != float(mr["subject_id_chance"]):
        raise ValueError("ESFR: the two identity reports have different subject-ID chance")
    subj_f, corr_f, tot_f = _subject_counts(mf)
    subj_r, corr_r, tot_r = _subject_counts(mr)
    if subj_f != subj_r or not np.array_equal(tot_f, tot_r):
        raise ValueError("ESFR: the two identity reports scored different subjects or epochs")
    keep = tot_f > 0
    subjects = np.array(subj_f, dtype=object)[keep]
    pos = {s: i for i, s in enumerate(subjects.tolist())}
    cf, cr, tot = corr_f[keep], corr_r[keep], tot_f[keep]

    def acc(correct: NDArray[np.int64]) -> Any:
        return lambda chosen: float(correct[[pos[s] for s in chosen.tolist()]].sum()
                                    / tot[[pos[s] for s in chosen.tolist()]].sum())

    def draws(stat: Any) -> tuple[float, float, NDArray[np.float64]]:  # same key -> same subject draws (paired)
        return subject_bootstrap(stat, subjects, make_rng(seed, "ESFR", "bootstrap"), b, ci)

    a_f, a_r = float(mf["subject_id_accuracy"]), float(mr["subject_id_accuracy"])
    lo_f, hi_f, d_f = draws(acc(cf))
    lo_r, hi_r, d_r = draws(acc(cr))
    out["identity"].update({
        "chance": c, "n_subjects": int(keep.sum()), "n_epochs_scored": int(tot.sum()),
        "fm": {"subject_id_accuracy": a_f, "ci": [lo_f, hi_f], "feature_source": mf.get("identity_feature_source")},
        "ref": {"subject_id_accuracy": a_r, "ci": [lo_r, hi_r], "feature_source": mr.get("identity_feature_source")},
    })
    if a_r - c <= delta:
        out["esfr"]["reason"] = (f"unstable denominator: A_id(ref) - chance = {a_r - c:.4f} <= near_chance_delta "
                                 f"{delta}")
        return out
    ratio = np.where(d_r - c > delta, (d_f - c) / np.where(d_r - c > delta, d_r - c, 1.0), np.nan)
    unstable = int(np.isnan(ratio).sum())
    out["esfr"].update({"value": (a_f - c) / (a_r - c), "n_unstable_draws": unstable})
    if unstable:
        out["esfr"]["reason"] = f"no CI: {unstable} of {b} bootstrap draws had A_id(ref) - chance <= {delta}"
    else:
        lo, hi = np.percentile(ratio, ci)
        out["esfr"]["ci"] = [float(lo), float(hi)]
    return out
