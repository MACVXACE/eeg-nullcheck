"""Module B on real data (NC-V2-001, docs/V2_FM_PLAN.md §3.7). Fail-hard: no skips.

The embedding files here hold real, non-synthetic features: the locked psd-lr feature steps (EpochBandpass ->
LogPSD), computed by the engine's own chunked L1 on real BNCI2014_001 epochs and stored as <f8. Through the frozen
lookup they must reproduce locked audit() with psd-lr exactly. Error paths edit copies of those real files in
tmp_path.
"""

import importlib.util
import io
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest

import eeg_nullcheck.probes.audit as au
from eeg_nullcheck.builders import build_moabb
from eeg_nullcheck.config import locked
from eeg_nullcheck.errors import EmbeddingProvenanceError
from eeg_nullcheck.fm import embeddings as E
from eeg_nullcheck.fm.harness import run_audit
from eeg_nullcheck.pipelines import cache_plan, make_psd_lr
from eeg_nullcheck.probes.engine import Engine

SEED = int(locked()["seed"])
EXTRACTOR = Path(__file__).resolve().parents[2] / "scripts" / "extract_fm_embeddings.py"


def _extractor():
    spec = importlib.util.spec_from_file_location("extract_fm_embeddings", EXTRACTOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _strip(d):
    if isinstance(d, dict):
        return {k: _strip(v) for k, v in d.items() if k not in ("created", "runtime_s", "n_jobs", "estimator")}
    if isinstance(d, list):
        return [_strip(v) for v in d]
    return d


def _j(result):
    return json.dumps(_strip(result.to_dict()), sort_keys=True)


def _reference_npz(ds, export_dir, out):
    """Real psd-lr features of every exported epoch, in export order, as a 'reference' embedding file."""
    meta = json.loads((export_dir / "export.json").read_text())
    prefix = cache_plan(make_psd_lr(SEED))[0]
    task = Engine._l1_chunked(ds.eeg, prefix, None)
    rows = E.pre_rows(ds)
    pre = Engine._l1_chunked(ds.eeg_pre[rows], prefix, None)
    prov = {"schema": E.NPZ_SCHEMA,
            "container": {k: meta[k] for k in ("container_sha256", "dataset_id", "n_epochs", "n_task_samples",
                                                "n_pre_samples", "n_pre_valid", "ch_names")},
            "model": {"kind": "reference", "pipeline": [repr(s) for s in prefix]},
            "pre_window": {"supported": True, "reason": None}, "embedding_dtype": "<f8"}
    arrays = (task, np.load(export_dir / "epoch_sha256.npy"), pre, np.load(export_dir / "pre_sha256.npy"), prov)
    return E.write_npz(out, *arrays), arrays


@pytest.fixture(scope="module")
def ref(bnci_s1, tmp_path_factory):
    root = tmp_path_factory.mktemp("fm")
    meta = E.export_container(bnci_s1, root / "export", "BNCI2014_001")
    sha, arrays = _reference_npz(bnci_s1, root / "export", root / "ref.npz")
    return {"root": root, "export": root / "export", "meta": meta, "npz": root / "ref.npz", "sha": sha,
            "arrays": arrays}


@pytest.fixture(scope="module")
def bnci_s12(manifest_path):
    return build_moabb("BNCI2014_001", [1, 2], manifest=manifest_path)


# --------------------------------------------------------------------------------------------- export
def test_export_round_trip(bnci_s1, ref, manifest_path):
    exp, meta = ref["export"], ref["meta"]
    eeg = np.load(exp / "eeg.npy")
    assert eeg.dtype == np.dtype("<f8") and eeg.tobytes() == np.ascontiguousarray(bnci_s1.eeg, "<f8").tobytes()
    rows = E.pre_rows(bnci_s1)
    assert np.array_equal(np.load(exp / "pre_index.npy"), rows)
    assert np.load(exp / "eeg_pre.npy").tobytes() == np.ascontiguousarray(bnci_s1.eeg_pre[rows], "<f8").tobytes()
    assert np.array_equal(E._raw(np.load(exp / "epoch_sha256.npy")), E._raw(E.epoch_digests(bnci_s1.eeg)))
    for name, sha in meta["files"].items():
        assert E.sha256_file(exp / name) == sha
    assert set(meta["files"]) == {"eeg.npy", "epoch_sha256.npy", "eeg_pre.npy", "pre_index.npy", "pre_sha256.npy"}
    assert not {"y", "subject", "labels"} & set(meta)  # no labels or subject ids leave the audit machine
    assert meta["container_sha256"] == E.container_sha256(bnci_s1)
    again = build_moabb("BNCI2014_001", [1], manifest=manifest_path)
    assert E.container_sha256(again) == meta["container_sha256"]  # stable across builds


def test_export_refuses_existing_directory_and_unknown_dataset(bnci_s1, ref, tmp_path):
    with pytest.raises(FileExistsError):
        E.export_container(bnci_s1, ref["export"], "BNCI2014_001")
    with pytest.raises(ValueError, match="canonical id"):
        E.export_container(bnci_s1, tmp_path / "x", "BCIC-IV-2a")


def test_extractor_reads_the_real_export_and_catches_a_changed_epoch(ref, tmp_path):
    x = _extractor()
    loaded = x.load_export(ref["export"])
    assert loaded["meta"]["container_sha256"] == ref["meta"]["container_sha256"]
    bad = tmp_path / "export"
    shutil.copytree(ref["export"], bad)
    mm = np.load(bad / "eeg.npy", mmap_mode="r+")
    mm[17, 3, 100] = np.nextafter(mm[17, 3, 100], np.inf)  # one ulp in one sample of a copy of a real epoch
    mm.flush()
    del mm
    meta = json.loads((bad / "export.json").read_text())
    meta["files"]["eeg.npy"] = x.sha256_file(bad / "eeg.npy")  # file check passes; the epoch check must not
    (bad / "export.json").write_text(json.dumps(meta))
    with pytest.raises(x.ExtractionError, match="epoch 17 does not match"):
        x.load_export(bad)


def test_extractor_and_package_writers_agree(ref, tmp_path):
    x = _extractor()
    task, dig, pre, pre_dig, prov = ref["arrays"]
    x.write_npz(tmp_path / "x.npz", task, dig, pre, pre_dig, prov)
    with zipfile.ZipFile(tmp_path / "x.npz") as a, zipfile.ZipFile(ref["npz"]) as b:
        assert a.namelist() == b.namelist()
        for name in a.namelist():
            assert a.read(name) == b.read(name), name


# --------------------------------------------------------------------------------------------- verify (NC-E016)
def test_verify_accepts_the_real_reference_file(bnci_s1, ref):
    v = E.verify(ref["npz"], bnci_s1, expected_sha256=E.read_sidecar(ref["npz"]), card=None)
    assert v["npz_sha256"] == ref["sha"] and v["container_sha256"] == ref["meta"]["container_sha256"]
    assert v["n_epochs"] == 288 == v["n_pre_valid"] and v["model"]["kind"] == "reference"


def _edited(ref, tmp_path, edit):
    task, dig, pre, pre_dig, prov = (np.array(a, copy=True) if isinstance(a, np.ndarray) else json.loads(json.dumps(a))
                                     for a in ref["arrays"])
    task, dig, pre, pre_dig, prov = edit(task, dig, pre, pre_dig, prov)
    out = tmp_path / "edited.npz"
    return out, E.write_npz(out, task, dig, pre, pre_dig, prov)


def _flip(d, i):
    raw = E._raw(d).copy()
    raw[i, 0] ^= 0xFF
    return raw.view(E.DIGEST).reshape(len(d))


def _swap(a, i, j):
    a = a.copy()
    a[[i, j]] = a[[j, i]]
    return a


EDITS = {
    "epoch_sha256": lambda t, d, p, pd, pr: (t, _flip(d, 41), p, pd, pr),
    "pre_sha256": lambda t, d, p, pd, pr: (t, d, p, _flip(pd, 7), pr),
    "container_sha256": lambda t, d, p, pd, pr: (t, d, p, pd, {**pr, "container": {**pr["container"],
                                                                                    "container_sha256": "0" * 64}}),
    "container.n_epochs": lambda t, d, p, pd, pr: (t, d, p, pd, {**pr, "container": {**pr["container"],
                                                                                      "n_epochs": 287}}),
    "embeddings": lambda t, d, p, pd, pr: (np.where(np.arange(t.size).reshape(t.shape) == 5, np.nan, t), d, p, pd,
                                           pr),
}


@pytest.mark.parametrize("check", sorted(EDITS))
def test_verify_rejects_each_edited_copy(bnci_s1, ref, tmp_path, check):
    out, sha = _edited(ref, tmp_path, EDITS[check])
    with pytest.raises(EmbeddingProvenanceError, match=rf"NC-E016.*'{check}'"):
        E.verify(out, bnci_s1, expected_sha256=sha, card=None)


def test_verify_rejects_a_missing_epoch_row(bnci_s1, ref, tmp_path):
    out, sha = _edited(ref, tmp_path, lambda t, d, p, pd, pr: (t[:-1], d[:-1], p, pd, pr))
    with pytest.raises(EmbeddingProvenanceError, match=r"'epoch_sha256'.*287 rows for 288 epochs"):
        E.verify(out, bnci_s1, expected_sha256=sha, card=None)


def test_verify_rejects_reordered_epochs(bnci_s1, ref, tmp_path):
    """Rows and digests swapped together: the file is self-consistent, but not epoch-for-epoch the container."""
    out, sha = _edited(ref, tmp_path, lambda t, d, p, pd, pr: (_swap(t, 3, 4), _swap(d, 3, 4), p, pd, pr))
    with pytest.raises(EmbeddingProvenanceError, match=r"'epoch_sha256'.*first at epoch 3"):
        E.verify(out, bnci_s1, expected_sha256=sha, card=None)


def test_verify_rejects_wrong_sha_and_missing_sidecar(bnci_s1, ref, tmp_path):
    with pytest.raises(EmbeddingProvenanceError, match="'npz SHA-256'"):
        E.verify(ref["npz"], bnci_s1, expected_sha256="0" * 64, card=None)
    shutil.copy(ref["npz"], tmp_path / "lonely.npz")
    with pytest.raises(EmbeddingProvenanceError, match="'sidecar'"):
        E.audit_frozen(bnci_s1, tmp_path / "lonely.npz", card=None)


def test_audit_frozen_stops_before_any_probe(bnci_s1, ref, tmp_path):
    out, _ = _edited(ref, tmp_path, EDITS["epoch_sha256"])
    stream = io.StringIO()
    with pytest.raises(EmbeddingProvenanceError):
        E.audit_frozen(bnci_s1, out, card=None, progress=True, stream=stream)
    assert stream.getvalue() == ""  # no headline, no probe started: P5 never had a chance to SKIP it


# --------------------------------------------------------------------------------------------- end to end
def test_bridge_equivalence_with_locked_audit(bnci_s1, ref):
    """Frozen lookup of real psd-lr features == locked audit() with psd-lr, on every probe (plan §3.7.2)."""
    got = E.audit_frozen(bnci_s1, ref["npz"], card=None, progress=False)
    assert got.verification["npz_sha256"] == ref["sha"]
    assert got.provenance["frozen_embeddings"]["checks"][-1] == "reference features (no card)"
    assert "FrozenEmbedding" in got.report.estimator
    assert got.identity is got.report  # one subject: no pooled identity diagnostic
    assert _j(got.report) == _j(au.audit(bnci_s1, estimator=make_psd_lr(SEED), n_jobs=1))


def test_esfr_on_real_reports_with_pooled_identity_diagnostic(bnci_s12, tmp_path):
    """Two real subjects. FM = psd features, ref = psd-lr, so every number pairs up and ESFR is exactly 1."""
    E.export_container(bnci_s12, tmp_path / "export", "BNCI2014_001")
    sha, _ = _reference_npz(bnci_s12, tmp_path / "export", tmp_path / "ref.npz")
    E.verify(tmp_path / "ref.npz", bnci_s12, expected_sha256=sha, card=None)
    fm, psd = E.make_fm_lr(tmp_path / "ref.npz", sha), make_psd_lr(SEED)
    task_fm, _ = run_audit(bnci_s12, fm, probes=["P3"], progress=False)
    task_ref, _ = run_audit(bnci_s12, psd, probes=["P3"], progress=False)
    id_fm = E.identity_report(bnci_s12, fm, task_fm, progress=False)
    id_ref = E.identity_report(bnci_s12, psd, task_ref, progress=False)
    assert id_fm is not task_fm and id_fm.scopes["fit_scope"] == "pooled" and list(id_fm.probes) == ["P3"]
    assert task_fm.scopes["fit_scope"] == "per-subject"
    out = E.esfr(task_fm, task_ref, id_fm, id_ref)
    assert out["identity"]["role"] == E.POOLED_ROLE
    assert out["task"]["fm"] == out["task"]["ref"]
    assert out["identity"]["fm"]["subject_id_accuracy"] == out["identity"]["ref"]["subject_id_accuracy"]
    assert out["identity"]["n_subjects"] == 2 and out["identity"]["chance"] == 0.5
    assert out["esfr"]["value"] == 1.0 and out["esfr"]["ci"] == [1.0, 1.0]
