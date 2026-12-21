"""Frozen foundation-model embeddings for NullCheck Module B (NC-V2-001, docs/V2_FM_PLAN.md §3).

Runs on a GPU host (Colab/Kaggle; see docs/FM_EXTRACTION.md) with the exact pins of
scripts/fm_extract_requirements.txt. Reads one container export (scripts/export_fm_container.py, written on the audit
machine) and one model of src/eeg_nullcheck/fm/models.yaml, and writes

    <out>/<dataset_id>__<model>@<sha12>.npz  and  <same>.npz.sha256

or, when the model's channels cannot be taken from the recording without interpolation,
<out>/<dataset_id>__<model>@<sha12>.skipped.json (exit code 3).

    python scripts/extract_fm_embeddings.py --export EXPORT_DIR --model signal-jepa --out OUT_DIR

Every export file and every epoch digest is re-checked before the model runs. Preprocessing is epoch-local:
channel selection by name (the only renaming is the owner-Q16 IFCN 1991 synonym map, logged), volts to the
model's input unit, resample_poly to the model's config.json rate (models.yaml expected_sfreq when config.json
declares none; sfreq_source records which), float32. The embedding is braindecode's own
model(x, return_features=True)["embedding"]. Every parameter outside the classification head must come from the
pinned checkpoint, else the script refuses.

Imports nothing from eeg_nullcheck, MNE or MOABB itself. torch, braindecode and huggingface_hub are imported inside
main(), so the pure helpers below are unit-tested in the audit environment, which never has torch.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib
import json
import math
import os
import platform
import sys
from fractions import Fraction
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray
from scipy.signal import resample_poly

REPO = Path(__file__).resolve().parents[1]
MODELS_YAML = REPO / "src" / "eeg_nullcheck" / "fm" / "models.yaml"
REQUIREMENTS = REPO / "scripts" / "fm_extract_requirements.txt"
EXPORT_SCHEMA = "nullcheck-fm-export/1"
NPZ_SCHEMA = "nullcheck-fm-embeddings/1"
DIGEST = np.dtype("S32")
UNIT_SCALE = {"V": 1.0, "mV": 1e3, "uV": 1e6}
EXIT_SKIPPED = 3


class ExtractionError(RuntimeError):
    """Any provenance or compatibility failure: the script stops and writes no npz."""


class ChannelMapError(ExtractionError):
    """The model needs channels the recording does not have (never interpolated or zero-filled)."""


# --------------------------------------------------------------------------------------------- helpers
def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def read_pins(path: Path = REQUIREMENTS) -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, _, ver = line.partition("==")
            if not ver:
                raise ExtractionError(f"{path}: '{line}' is not an exact '==' pin")
            pins[name.strip()] = ver.strip()
    return pins


def check_pins(pins: dict[str, str]) -> dict[str, str]:
    """Installed versions; ExtractionError unless every pin matches exactly."""
    found: dict[str, str] = {}
    for name in pins:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = "not installed"
    bad = {n: (pins[n], found[n]) for n in pins if found[n] != pins[n]}
    if bad:
        raise ExtractionError("environment does not match scripts/fm_extract_requirements.txt: "
                              + ", ".join(f"{n} wants {w}, has {h}" for n, (w, h) in bad.items()))
    return found


def epoch_digest(x: NDArray[Any]) -> bytes:
    """SHA-256 of one epoch's little-endian float64 bytes (C order); identical to eeg_nullcheck.fm.embeddings."""
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").data).digest()


def check_digests(arr: NDArray[Any], digests: NDArray[np.bytes_], what: str) -> None:
    raw = np.ascontiguousarray(digests).view(np.uint8).reshape(len(digests), 32)
    if len(arr) != len(digests):
        raise ExtractionError(f"{what}: {len(arr)} epochs but {len(digests)} digests")
    for i in range(len(arr)):
        if epoch_digest(arr[i]) != raw[i].tobytes():
            raise ExtractionError(f"{what}: epoch {i} does not match its exported SHA-256")


def load_export(export_dir: Path) -> dict[str, Any]:
    """export.json, file SHA-256s and every epoch digest; returns memory-mapped arrays."""
    meta_path = export_dir / "export.json"
    meta = json.loads(meta_path.read_text())
    if meta.get("schema") != EXPORT_SCHEMA:
        raise ExtractionError(f"{meta_path}: schema {meta.get('schema')!r} != {EXPORT_SCHEMA!r}")
    for name, sha in meta["files"].items():
        have = sha256_file(export_dir / name)
        if have != sha:
            raise ExtractionError(f"{export_dir / name}: SHA-256 {have} != export.json {sha}")
    eeg = np.load(export_dir / "eeg.npy", mmap_mode="r")
    task = np.load(export_dir / "epoch_sha256.npy")
    check_digests(eeg, task, "eeg.npy")
    pre = pre_dig = None
    if meta["n_pre_samples"] is not None:
        pre = np.load(export_dir / "eeg_pre.npy", mmap_mode="r")
        pre_dig = np.load(export_dir / "pre_sha256.npy")
        check_digests(pre, pre_dig, "eeg_pre.npy")
    return {"meta": meta, "export_json_sha256": sha256_file(meta_path), "eeg": eeg, "task": task,
            "pre": pre, "pre_sha256": pre_dig}


def vocab_names(obj: Any) -> list[str]:
    """Channel names of a braindecode vocabulary constant (whitespace string, names, chs_info dicts or tuples)."""
    if isinstance(obj, str):
        return obj.split()
    names = []
    for item in obj:
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, dict):
            names.append(str(item["ch_name"]))
        else:
            names.append(str(item[0]))
    return names


def select_channels(ch_names: list[str], mode: str, vocab: list[str] | None,
                    synonyms: dict[str, str] | None = None) -> tuple[list[int], list[str], dict[str, str]]:
    """(container indices, names given to the model, renamed {recording name: model name}).

    Never interpolates or zero-fills. The only renaming is the owner-Q16 synonym map (models.yaml
    channel_synonyms): a channel takes its synonym only when its own name is not in the vocabulary, the synonym is,
    and the recording has no channel of that name. Mode 'any' passes every channel under its own name.
    """
    if mode == "any":
        return list(range(len(ch_names))), list(ch_names), {}
    if vocab is None:
        raise ExtractionError(f"channel mode {mode!r} needs a vocabulary")
    in_vocab = {v.upper() for v in vocab}
    in_rec = {n.upper() for n in ch_names}
    syn = {k.upper(): v for k, v in (synonyms or {}).items()}
    names: list[str | None] = []
    for n in ch_names:
        s = syn.get(n.upper())
        if n.upper() in in_vocab:
            names.append(n)
        elif s is not None and s.upper() in in_vocab and s.upper() not in in_rec:
            names.append(s)
        else:
            names.append(None)
    if mode == "vocabulary":
        idx = [i for i, m in enumerate(names) if m is not None]
        if not idx:
            raise ChannelMapError(f"no recording channel is in the model vocabulary ({len(vocab)} names)")
        model_names = [str(names[i]) for i in idx]
    elif mode == "template":
        pos = {str(m).upper(): i for i, m in enumerate(names) if m is not None}
        missing = [v for v in vocab if v.upper() not in pos]
        if missing:
            raise ChannelMapError(f"{len(missing)} of {len(vocab)} template channels are not in the recording: "
                                  + " ".join(missing))
        idx, model_names = [pos[v.upper()] for v in vocab], list(vocab)
    else:
        raise ExtractionError(f"unknown channel mode {mode!r}")
    renamed = {ch_names[i]: str(names[i]) for i in idx if str(names[i]).upper() != ch_names[i].upper()}
    return idx, model_names, renamed


def resample_ratio(src: float, dst: float) -> tuple[int, int]:
    """(up, down) for resample_poly from src to dst Hz; both rates must be integers."""
    if src != int(src) or dst != int(dst):
        raise ExtractionError(f"resample_poly needs integer rates, got {src} -> {dst}")
    f = Fraction(int(dst), int(src))
    return f.numerator, f.denominator


def model_sfreq(config: dict[str, Any], spec: dict[str, Any]) -> tuple[float, str]:
    """(rate the model is fed, sfreq_source). config.json's sfreq when it declares one (it must equal models.yaml
    expected_sfreq when that is set); models.yaml expected_sfreq when config.json omits sfreq or sets it to null."""
    declared, expected = config.get("sfreq"), spec.get("expected_sfreq")
    if declared is not None:
        if expected is not None and float(declared) != float(expected):
            raise ExtractionError(f"config.json sfreq {declared} != models.yaml expected_sfreq {expected}")
        return float(declared), "config_json"
    if expected is None:
        raise ExtractionError(f"{spec['repo']} config.json declares no sfreq and models.yaml has no expected_sfreq")
    return float(expected), "models_yaml_fallback"


def out_samples(n: int, up: int, down: int) -> int:
    return math.ceil(n * up / down)


def preprocess(x: NDArray[Any], idx: list[int], scale: float, up: int, down: int) -> NDArray[np.float32]:
    """Epoch-local: channel selection, unit scale, resample_poly(padtype='line'), float32."""
    y = np.asarray(x, dtype=np.float64)[:, idx, :] * scale
    if (up, down) != (1, 1):
        y = resample_poly(y, up, down, axis=-1, padtype="line")
    return np.ascontiguousarray(y, dtype=np.float32)


def write_npz(path: Path, embeddings: NDArray[Any], epoch_sha256: NDArray[np.bytes_],
              pre_embeddings: NDArray[Any], pre_sha256: NDArray[np.bytes_], provenance: dict[str, Any]) -> str:
    """Same file layout as eeg_nullcheck.fm.embeddings.write_npz (tests/realdata checks both writers agree)."""
    with open(path, "wb") as f:
        np.savez(f, embeddings=embeddings, epoch_sha256=np.asarray(epoch_sha256, dtype=DIGEST),
                 pre_embeddings=pre_embeddings, pre_sha256=np.asarray(pre_sha256, dtype=DIGEST),
                 provenance=np.array(json.dumps(provenance, sort_keys=True)))
    sha = sha256_file(path)
    Path(f"{path}.sha256").write_text(f"{sha}  {path.name}\n")
    return sha


def resolve(dotted: str) -> Any:
    module, _, attr = dotted.partition(":")
    return getattr(importlib.import_module(module), attr)


def forward_kwargs(spec: dict[str, Any], selected: list[str]) -> dict[str, Any]:
    return {k: (selected if v == "$selected" else v) for k, v in spec.get("forward_kwargs", {}).items()}


# --------------------------------------------------------------------------------------------- torch part
def embed(model: Any, torch: Any, x: NDArray[Any], idx: list[int], scale: float, up: int, down: int,
          fwd: dict[str, Any], device: str, batch: int) -> NDArray[np.float32]:
    rows = []
    with torch.no_grad():
        for a in range(0, len(x), batch):
            xb = torch.from_numpy(preprocess(x[a:a + batch], idx, scale, up, down)).to(device)
            out = model(xb, return_features=True, **fwd)["embedding"]
            if out.ndim != 2:
                raise ExtractionError(f"embedding has shape {tuple(out.shape)}, expected (batch, dim)")
            rows.append(out.float().cpu().numpy())
    return np.ascontiguousarray(np.concatenate(rows), dtype=np.float32)


def untrained_params(model: Any) -> list[str]:
    """Parameters outside final_layer that the checkpoint did not supply (braindecode's load record)."""
    prov = model.__dict__.get("_pretrained_provenance") or {}
    loaded = set(prov.get("loaded") or ())
    return [n for n, _ in model.named_parameters() if n not in loaded and not n.startswith("final_layer.")]


def build(cls: Any, spec: dict[str, Any], selected: list[str], n_times: int, sfreq: float) -> Any:
    model = cls.from_pretrained(spec["repo"], revision=spec["revision"], n_chans=len(selected),
                                chs_info=[{"ch_name": n} for n in selected], n_times=n_times, sfreq=sfreq,
                                **spec.get("init_kwargs", {}))
    missing = untrained_params(model)
    if missing:
        raise ExtractionError(f"{len(missing)} parameters outside the head are not from the checkpoint: "
                              + ", ".join(missing[:20]))
    return model.eval()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--export", type=Path, required=True, help="container export directory")
    ap.add_argument("--model", required=True, help="model key in src/eeg_nullcheck/fm/models.yaml")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args(argv)

    found = check_pins(read_pins())
    doc = yaml.safe_load(MODELS_YAML.read_text())
    spec = doc["models"][args.model]
    exp = load_export(args.export)
    meta = exp["meta"]
    stem = f"{meta['dataset_id']}__{args.model}@{spec['revision'][:12]}"
    args.out.mkdir(parents=True, exist_ok=True)

    vocab = vocab_names(resolve(spec["channels"]["vocabulary"])) if "vocabulary" in spec["channels"] else None
    try:
        idx, selected, renamed = select_channels(meta["ch_names"], spec["channels"]["mode"], vocab,
                                                 doc["channel_synonyms"])
    except ChannelMapError as exc:
        (args.out / f"{stem}.skipped.json").write_text(json.dumps(
            {"dataset_id": meta["dataset_id"], "model": args.model, "revision": spec["revision"],
             "container_sha256": meta["container_sha256"], "status": "SKIPPED (channel map)", "reason": str(exc)},
            indent=2, sort_keys=True) + "\n")
        print(f"SKIPPED (channel map): {exc}", file=sys.stderr)
        return EXIT_SKIPPED

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS; set before CUDA init
    import braindecode.models as bm
    import torch
    from huggingface_hub import hf_hub_download

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise ExtractionError("--device cuda but no CUDA device is visible")
        cap = torch.cuda.get_device_capability()
        arch = f"sm_{cap[0]}{cap[1]}"
        if arch not in torch.cuda.get_arch_list():
            raise ExtractionError(f"torch {torch.__version__} has no kernels for this GPU ({arch}); use --device cpu")

    files = {name: hf_hub_download(spec["repo"], name, revision=spec["revision"])
             for name in ["README.md", "config.json", *spec["weights"]]}
    readme_sha = sha256_file(files["README.md"])
    if readme_sha != spec["readme_sha256"]:
        raise ExtractionError(f"README.md at {spec['revision']} is {readme_sha}, models.yaml pins "
                              f"{spec['readme_sha256']}")
    config = json.loads(Path(files["config.json"]).read_text())
    sfreq, sfreq_source = model_sfreq(config, spec)
    up, down = resample_ratio(float(meta["sfreq"]), float(sfreq))
    scale = UNIT_SCALE[spec["input_unit"]] / UNIT_SCALE[meta["units"]]
    n_task = out_samples(meta["n_task_samples"], up, down)
    fwd = forward_kwargs(spec, selected)
    cls = getattr(bm, spec["class"])

    model = build(cls, spec, selected, n_task, float(sfreq)).to(args.device)
    emb = embed(model, torch, exp["eeg"], idx, scale, up, down, fwd, args.device, args.batch_size)
    card_datasets = getattr(getattr(model, "card_data", None), "datasets", None)
    n_params = sum(p.numel() for p in model.parameters())

    pre_window: dict[str, Any] = {"supported": False, "reason": "the container has no pre-cue windows"}
    pre_emb = np.zeros((0, emb.shape[1]), dtype=np.float32)
    pre_dig = np.zeros(0, dtype=DIGEST)
    n_pre = None
    if exp["pre"] is not None:
        n_pre = out_samples(meta["n_pre_samples"], up, down)
        try:
            pre_model = build(cls, spec, selected, n_pre, float(sfreq)).to(args.device)
            pre_emb = embed(pre_model, torch, exp["pre"], idx, scale, up, down, fwd, args.device, args.batch_size)
            pre_dig = exp["pre_sha256"]
            pre_window = {"supported": True, "reason": None}
        except torch.OutOfMemoryError:
            raise
        except (ValueError, RuntimeError, TypeError, AssertionError, ExtractionError) as exc:
            pre_window = {"supported": False, "reason": f"{type(exc).__name__}: {exc}"[:1000]}
            pre_emb = np.zeros((0, emb.shape[1]), dtype=np.float32)

    provenance = {
        "schema": NPZ_SCHEMA,
        "container": {k: meta[k] for k in ("container_sha256", "dataset_id", "n_epochs", "n_task_samples",
                                            "n_pre_samples", "n_pre_valid", "ch_names")}
        | {"export_json_sha256": exp["export_json_sha256"]},
        "model": {"kind": "hf", "hf_repo": spec["repo"], "hf_commit_sha": spec["revision"],
                  "card_readme_sha256": readme_sha, "braindecode_card_datasets": card_datasets,
                  "class": spec["class"], "init_kwargs": spec.get("init_kwargs", {}),
                  "forward_kwargs": sorted(fwd), "config_sha256": sha256_file(files["config.json"]),
                  "config_sfreq": config.get("sfreq"),
                  "weights": {n: sha256_file(files[n]) for n in spec["weights"]},
                  "n_params": n_params, "untrained_outside_head": []},
        "channels": {"mode": spec["channels"]["mode"], "vocabulary": spec["channels"].get("vocabulary"),
                     "used": selected, "recording_names": [meta["ch_names"][i] for i in idx],
                     "renamed": renamed, "synonym_map": doc["channel_synonyms"],
                     "dropped": [n for i, n in enumerate(meta["ch_names"]) if i not in idx]},
        "preprocessing": [
            {"op": "channel_select", "n_used": len(selected), "renamed": renamed},
            {"op": "scale", "from": meta["units"], "to": spec["input_unit"], "factor": scale,
             "unit_source": spec["unit_source"]},
            {"op": "resample_poly", "from_hz": meta["sfreq"], "to_hz": sfreq, "up": up, "down": down,
             "padtype": "line", "sfreq_source": sfreq_source},
            {"op": "cast", "dtype": "float32"}],
        "extraction": {"call": doc["embedding"]["call"], "pooling": doc["embedding"]["pooling"],
                       "d": int(emb.shape[1]), "device": args.device, "batch_size": args.batch_size,
                       "deterministic_algorithms": True, "eval_mode": True, "no_grad": True,
                       "n_times_task": n_task, "n_times_pre": n_pre,
                       "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None},
        "embedding_dtype": "<f4",
        "pre_window": pre_window,
        "software": {"python": platform.python_version(), **found, "cuda": torch.version.cuda,
                     "cudnn": torch.backends.cudnn.version()},
        "extractor": {"script_sha256": sha256_file(Path(__file__)), "models_yaml_sha256": sha256_file(MODELS_YAML),
                      "models_yaml_owner_status": doc.get("owner_status")},
        "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    sha = write_npz(args.out / f"{stem}.npz", emb, exp["task"], pre_emb, pre_dig, provenance)
    print(f"wrote {args.out / stem}.npz  sha256 {sha}  embeddings {emb.shape}  pre {pre_emb.shape} "
          f"({'supported' if pre_window['supported'] else pre_window['reason']})")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ExtractionError as exc:
        print(f"extract_fm_embeddings: {exc}", file=sys.stderr)
        sys.exit(2)
