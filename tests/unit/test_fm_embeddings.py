"""Data-free properties of Module B (NC-V2-001, docs/V2_FM_PLAN.md §3).

Model-card checks use the committed real card snapshots. ESFR checks use small subject-confusion count tables
(CLAUDE.md §1: small index/label/metadata arrays for verdict-rule properties). The only signal is a sinusoid for
resample_poly length arithmetic and epoch-locality. Real-data paths (export, verify, bridge equivalence, ESFR on
real reports) live in tests/realdata/test_fm_embeddings_real.py.
"""

import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from eeg_nullcheck.errors import EmbeddingProvenanceError
from eeg_nullcheck.fm import contamination as c
from eeg_nullcheck.fm import embeddings as E

REPO = Path(__file__).resolve().parents[2]
FIX = REPO / "tests" / "fixtures" / "hf_cards"
EXTRACTOR = REPO / "scripts" / "extract_fm_embeddings.py"
ROSTER = ["cbramod-pretrained", "eegpt-pretrained", "labram-pretrained", "STEEGFormer-base", "signal-jepa",
          "mirepnet-pretrained"]  # docs/V2_FM_PLAN.md §5.2
GPU_ONLY = {"torch", "braindecode", "huggingface_hub", "safetensors"}


def _extractor():
    spec = importlib.util.spec_from_file_location("extract_fm_embeddings", EXTRACTOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield node, [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node, [node.module.split(".")[0]]


# --------------------------------------------------------------------------------------------- environments
def test_audit_venv_has_no_torch_or_braindecode():
    for name in ("torch", "braindecode"):
        assert importlib.util.find_spec(name) is None, f"{name} is installed in the audit environment"


def test_src_never_imports_gpu_packages():
    for path in (REPO / "src").rglob("*.py"):
        for _, names in _imports(ast.parse(path.read_text())):
            assert not GPU_ONLY & set(names), f"{path} imports {names}"


def test_extractor_imports_gpu_packages_only_inside_main_and_nothing_from_nullcheck():
    tree = ast.parse(EXTRACTOR.read_text())
    top = {n for _, names in _imports(ast.Module([s for s in tree.body if isinstance(s, ast.Import | ast.ImportFrom)],
                                                 [])) for n in names}
    assert top and not GPU_ONLY & top
    for _, names in _imports(tree):
        assert not {"eeg_nullcheck", "mne", "moabb"} & set(names)
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    body = ast.dump(main)
    assert "'torch'" in body and "'braindecode.models'" in body
    env = next(i for i, s in enumerate(main.body) if "CUBLAS_WORKSPACE_CONFIG" in ast.dump(s))
    imp = next(i for i, s in enumerate(main.body) if isinstance(s, ast.Import) and s.names[0].name == "torch")
    assert env < imp  # deterministic cuBLAS must be configured before torch initialises CUDA


def test_extractor_pins_are_exact_and_match_models_yaml():
    x = _extractor()
    pins = x.read_pins()
    assert set(pins) == {"braindecode", "torch", "huggingface_hub", "safetensors", "numpy", "scipy", "PyYAML"}
    doc = yaml.safe_load((REPO / "src" / "eeg_nullcheck" / "fm" / "models.yaml").read_text())
    assert pins["braindecode"] == doc["braindecode"]


# --------------------------------------------------------------------------------------------- models.yaml
def test_models_yaml_pins_every_roster_model_to_its_p7_fixture():
    doc = yaml.safe_load((REPO / "src" / "eeg_nullcheck" / "fm" / "models.yaml").read_text())
    assert doc["schema"] == "nullcheck-fm-models/1"
    assert list(doc["models"]) == ROSTER
    sums = dict(reversed(line.split("  ", 1)) for line in (FIX / "SHA256SUMS").read_text().splitlines())
    for name, spec in doc["models"].items():
        snap = next(FIX.glob(f"{name}@*"))
        api = json.loads((snap / "api.json").read_text())
        assert spec["repo"] == f"braindecode/{name}"
        assert spec["revision"] == api["sha"]
        assert spec["readme_sha256"] == sums[f"{snap.name}/README.md"]
        assert set(spec["weights"]) <= {s["rfilename"] for s in api["siblings"]}
        assert spec["channels"]["mode"] in ("any", "vocabulary", "template")
        assert spec["input_unit"] in ("V", "mV", "uV")
        assert spec["sfreq_evidence"] and spec["unit_evidence"]
        # owner Q13: uV everywhere; the source never overclaims
        assert spec["input_unit"] == "uV"
        assert spec["unit_source"] == ("card_documented" if name == "signal-jepa" else "assumed_uV_unverified")
    assert doc["owner_status"] == "approved"


# --------------------------------------------------------------------------------------------- extractor helpers
def test_resample_ratios_for_the_roster_rates():
    x = _extractor()
    assert x.resample_ratio(250.0, 200) == (4, 5)
    assert x.resample_ratio(250.0, 256) == (128, 125)
    assert x.resample_ratio(250.0, 128) == (64, 125)
    assert x.resample_ratio(250.0, 250) == (1, 1)
    with pytest.raises(x.ExtractionError):
        x.resample_ratio(250.0, 200.5)


def test_model_sfreq_uses_config_json_then_models_yaml_fallback():
    x = _extractor()
    spec = {"repo": "braindecode/m", "expected_sfreq": 200}
    assert x.model_sfreq({"sfreq": 200}, spec) == (200.0, "config_json")
    assert x.model_sfreq({"sfreq": 200.0}, spec) == (200.0, "config_json")
    assert x.model_sfreq({}, spec) == (200.0, "models_yaml_fallback")
    assert x.model_sfreq({"sfreq": None}, spec) == (200.0, "models_yaml_fallback")
    assert x.model_sfreq({"sfreq": 256}, {"repo": "braindecode/m", "expected_sfreq": None}) == (256.0, "config_json")
    with pytest.raises(x.ExtractionError, match=r"!= models\.yaml expected_sfreq"):
        x.model_sfreq({"sfreq": 256}, spec)
    for config in ({}, {"sfreq": None}):
        with pytest.raises(x.ExtractionError, match=r"declares no sfreq and models\.yaml has no expected_sfreq"):
            x.model_sfreq(config, {"repo": "braindecode/m", "expected_sfreq": None})


def test_every_roster_model_has_an_expected_sfreq_with_evidence():
    """The models.yaml fallback must exist for every model; STEEGFormer's 128 Hz is quoted from its pinned card."""
    doc = yaml.safe_load((REPO / "src" / "eeg_nullcheck" / "fm" / "models.yaml").read_text())
    rates = {name: spec["expected_sfreq"] for name, spec in doc["models"].items()}
    assert rates == {"cbramod-pretrained": 200, "eegpt-pretrained": 256, "labram-pretrained": 200,
                     "STEEGFormer-base": 128, "signal-jepa": 128, "mirepnet-pretrained": 250}
    card = (next(FIX.glob("STEEGFormer-base@*")) / "README.md").read_text()
    quote = "Preprocessing: notch, 0.1-64 Hz band-pass, 128 Hz, per-channel z-score (E.3)"
    assert quote in card and quote in doc["models"]["STEEGFormer-base"]["sfreq_evidence"]


def test_init_kwargs_are_the_pre_registered_compatibility_settings():
    """Only settings that make the checkpoint load in full; LaBraM keeps its trained final norm (no fc_norm)."""
    doc = yaml.safe_load((REPO / "src" / "eeg_nullcheck" / "fm" / "models.yaml").read_text())
    assert {name: spec["init_kwargs"] for name, spec in doc["models"].items()} == {
        "cbramod-pretrained": {}, "eegpt-pretrained": {"chan_proj_type": "none"},
        "labram-pretrained": {"use_mean_pooling": False}, "STEEGFormer-base": {},
        "signal-jepa": {"channel_embedding": "pretrain_aligned"}, "mirepnet-pretrained": {}}


def test_preprocess_length_and_epoch_locality():
    """resample_poly length arithmetic, and each epoch's output does not depend on its batch (epoch-local)."""
    x = _extractor()
    t = np.arange(500) / 250.0
    batch = np.stack([np.stack([np.sin(2 * np.pi * f * t) for f in (3.0, 7.0, 11.0)]) * 1e-5 * k
                      for k in (1, 2, 3)])
    for up, down in ((4, 5), (128, 125), (64, 125), (1, 1)):
        out = x.preprocess(batch, [2, 0], 1e6, up, down)
        assert out.dtype == np.float32 and out.shape == (3, 2, x.out_samples(500, up, down))
        for i in range(3):
            assert np.array_equal(out[i], x.preprocess(batch[i:i + 1], [2, 0], 1e6, up, down)[0])
    assert x.out_samples(325, 64, 125) == 167 and x.out_samples(500, 128, 125) == 512


def test_channel_selection_never_invents_channels():
    x = _extractor()
    rec = ["Fz", "FC3", "cz", "POz"]
    assert x.select_channels(rec, "any", None) == ([0, 1, 2, 3], rec, {})
    assert x.select_channels(rec, "vocabulary", ["CZ", "FZ", "O1"]) == ([0, 2], ["Fz", "cz"], {})
    assert x.select_channels(rec, "template", ["POz", "Fz"]) == ([3, 0], ["POz", "Fz"], {})
    with pytest.raises(x.ChannelMapError, match="1 of 3 template channels are not in the recording: O1"):
        x.select_channels(rec, "template", ["POz", "Fz", "O1"])
    with pytest.raises(x.ChannelMapError):
        x.select_channels(rec, "vocabulary", ["O1", "O2"])
    assert x.vocab_names("A B\n C") == ["A", "B", "C"]
    assert x.vocab_names([{"ch_name": "A"}, ("B", (0, 0, 0)), "C"]) == ["A", "B", "C"]


# ds004504 container channel names (container metadata, IFCN 1991 old 10-20 temporal names)
DA_NAMES = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6", "Fz",
            "Cz", "Pz"]
MODERN = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8", "Fz",
          "Cz", "Pz", "Oz"]
IFCN = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def test_synonym_map_is_exactly_the_four_ifcn_pairs():
    assert E.channel_synonyms() == IFCN
    doc = yaml.safe_load((REPO / "src" / "eeg_nullcheck" / "fm" / "models.yaml").read_text())
    assert doc["channel_synonyms"] == IFCN


def test_synonyms_rescue_the_four_temporal_channels_and_nothing_else():
    x = _extractor()
    idx, names, renamed = x.select_channels(DA_NAMES, "vocabulary", MODERN, IFCN)
    assert idx == list(range(19)) and renamed == IFCN
    assert names[12:16] == ["T7", "T8", "P7", "P8"] and names[:12] == DA_NAMES[:12]
    without, _, none = x.select_channels(DA_NAMES, "vocabulary", MODERN, None)
    assert len(without) == 15 and none == {}  # no map, no renaming: the four are dropped
    # a vocabulary that knows the old names keeps them: no renaming when it is not needed
    assert x.select_channels(DA_NAMES, "vocabulary", DA_NAMES, IFCN)[2] == {}
    # never renames outside the map, and never onto a name the recording already has
    _, _, r = x.select_channels(["T3", "T7", "Fpz"], "vocabulary", ["T7", "Fp1", "FPZ1"], IFCN)
    assert r == {}
    # 'any' mode passes names unchanged
    assert x.select_channels(DA_NAMES, "any", None, IFCN)[2] == {}
    # template mode may use a synonym, and still never invents a channel
    assert x.select_channels(["T3", "Cz"], "template", ["Cz", "T7"], IFCN) == ([1, 0], ["Cz", "T7"], {"T3": "T7"})
    with pytest.raises(x.ChannelMapError, match="Oz"):
        x.select_channels(DA_NAMES, "template", MODERN, IFCN)


def test_check_channels_accepts_only_ifcn_renames_of_container_channels():
    block = {"recording_names": DA_NAMES, "renamed": dict(IFCN)}
    assert E.check_channels(block, DA_NAMES) == IFCN
    for bad in ({**block, "renamed": {"T3": "T8"}}, {**block, "renamed": {"Fp1": "Fp2"}},
                {**block, "renamed": {"T3": "T7", "A1": "M1"}}):
        with pytest.raises(EmbeddingProvenanceError, match=r"NC-E016.*'channels\.renamed'"):
            E.check_channels(bad, DA_NAMES)
    with pytest.raises(EmbeddingProvenanceError, match=r"'channels\.recording_names'"):
        E.check_channels({**block, "recording_names": [*DA_NAMES, "T7"]}, DA_NAMES)
    with pytest.raises(EmbeddingProvenanceError, match=r"'channels\.renamed'"):
        E.check_channels({"recording_names": DA_NAMES}, DA_NAMES)


def test_extractor_digest_equals_package_digest():
    x = _extractor()
    t = np.sin(np.arange(40, dtype=np.float64)).reshape(2, 20)
    assert x.epoch_digest(t) == E.epoch_digest(t) == hashlib.sha256(t.astype("<f8").tobytes()).digest()


# --------------------------------------------------------------------------------------------- model card (NC-E016)
def _model_block(card):
    return {"kind": "hf", "hf_repo": card.repo, "hf_commit_sha": card.commit_sha,
            "card_readme_sha256": card.readme_sha256, "braindecode_card_datasets": list(card.datasets)}


@pytest.mark.parametrize("name", ROSTER)
def test_check_model_accepts_its_own_real_card(name):
    card = c.load_offline(f"braindecode/{name}", FIX)
    assert E.check_model(_model_block(card), card)["hf_commit_sha"] == card.commit_sha


@pytest.mark.parametrize(("key", "value"), [("hf_commit_sha", "0" * 40), ("card_readme_sha256", "0" * 64),
                                            ("hf_repo", "braindecode/labram-pretrained"),
                                            ("braindecode_card_datasets", ["nm000338"]),
                                            ("braindecode_card_datasets", None)])
def test_check_model_rejects_any_card_difference(key, value):
    card = c.load_offline("braindecode/signal-jepa", FIX)
    block = {**_model_block(card), key: value}
    with pytest.raises(EmbeddingProvenanceError, match=rf"NC-E016.*'model\.{key}'"):
        E.check_model(block, card)


def test_check_model_kind_rules():
    card = c.load_offline("braindecode/signal-jepa", FIX)
    with pytest.raises(EmbeddingProvenanceError, match="needs its P7 card"):
        E.check_model(_model_block(card), None)
    with pytest.raises(EmbeddingProvenanceError, match="reference-feature file has no model card"):
        E.check_model({"kind": "reference"}, card)
    with pytest.raises(EmbeddingProvenanceError, match="model kind"):
        E.check_model({"kind": "other"}, None)
    assert E.check_model({"kind": "reference", "pipeline": ["x"]}, None) == {"kind": "reference", "pipeline": ["x"]}


def test_sidecar_errors(tmp_path):
    npz = tmp_path / "a.npz"
    with pytest.raises(EmbeddingProvenanceError, match=r"'sidecar'.*missing"):
        E.read_sidecar(npz)
    (tmp_path / "a.npz.sha256").write_text(f"{'0' * 64}  b.npz\n")
    with pytest.raises(EmbeddingProvenanceError, match="'sidecar'"):
        E.read_sidecar(npz)
    (tmp_path / "a.npz.sha256").write_text(f"{'0' * 64}  a.npz\n")
    assert E.read_sidecar(npz) == "0" * 64
    assert EmbeddingProvenanceError.code == "NC-E016"


# --------------------------------------------------------------------------------------------- ESFR (pure)
def _report(correct, totals, fit_scope="pooled", chance=0.5, b=200, seed=7, task=0.7, subj_id=True):
    n = len(correct)
    counts = np.zeros((n, n), dtype=int)
    for i, (k, tot) in enumerate(zip(correct, totals, strict=True)):
        counts[i, i] = k
        counts[i, (i + 1) % n] = tot - k
    acc = sum(correct) / sum(totals)
    p3 = ({"subject_id_accuracy": acc, "subject_id_chance": 1.0 / n, "identity_feature_source": "s",
           "subject_confusion": {"subjects": [str(i + 1) for i in range(n)], "counts": counts.tolist()}}
          if subj_id else {"subject_id": "not applicable to per-subject models"})
    return {"dataset": {"n_epochs": sum(totals)}, "user_split": "Naive shuffled 5-fold (common practice)",
            "scopes": {"fit_scope": fit_scope, "label_scope": "trial", "claim": "cross-session"},
            "oracle": {"seed": seed, "bootstrap_b": b}, "headline": {"score": task, "ci": [0.6, 0.8], "chance": chance},
            "probes": {"P3": {"metrics": p3}}}


def test_esfr_identical_features_give_one_with_a_degenerate_ci():
    r = _report([40, 30, 35], [50, 50, 50])
    out = E.esfr(r, copy.deepcopy(r), r, copy.deepcopy(r))
    assert out["esfr"]["value"] == 1.0 and out["esfr"]["ci"] == [1.0, 1.0]
    assert out["identity"]["fm"] == out["identity"]["ref"]
    assert out["identity"]["role"] == "same split as the task headline"


def test_esfr_formula_paired_ci_and_determinism():
    fm, ref = _report([45, 44, 46], [50, 50, 50]), _report([30, 25, 35], [50, 50, 50])
    out = E.esfr(fm, ref, fm, ref)
    c_id = 1 / 3
    assert out["esfr"]["value"] == pytest.approx((0.9 - c_id) / (0.6 - c_id))
    lo, hi = out["esfr"]["ci"]
    assert lo <= out["esfr"]["value"] <= hi and out["esfr"]["n_unstable_draws"] == 0
    assert out == E.esfr(fm, ref, fm, ref)
    assert out["identity"]["n_subjects"] == 3 and out["identity"]["n_epochs_scored"] == 150
    assert "no threshold and no verdict" in out["non_claims"]


def test_esfr_pooled_diagnostic_is_labelled_apart_from_the_headline():
    task = _report([0], [1], fit_scope="per-subject", subj_id=False)
    task["dataset"] = {"n_epochs": 150}
    ident = _report([45, 44, 46], [50, 50, 50], fit_scope="pooled")
    out = E.esfr(task, task, ident, ident)
    assert out["task"]["fit_scope"] == "per-subject" and out["identity"]["fit_scope"] == "pooled"
    assert out["identity"]["role"] == E.POOLED_ROLE and "never the within-subject headline" in E.POOLED_ROLE


def test_esfr_na_cases():
    fm = _report([45, 44, 46], [50, 50, 50])
    near = _report([18, 17, 19], [50, 50, 50])  # A_id(ref) - 1/3 = 0.0267 <= near_chance_delta
    out = E.esfr(fm, near, fm, near)
    assert out["esfr"]["value"] is None and "unstable denominator" in out["esfr"]["reason"]
    none = _report([0], [1], subj_id=False)
    out = E.esfr(none, none, none, none)
    assert out["esfr"]["value"] is None and "not applicable to per-subject models" in out["esfr"]["reason"]


@pytest.mark.parametrize("field", ["dataset", "seed", "user_split", "scopes"])
def test_esfr_refuses_reports_from_different_runs(field):
    fm, ref = _report([45, 44, 46], [50, 50, 50]), _report([30, 25, 35], [50, 50, 50])
    if field == "seed":
        ref["oracle"]["seed"] = 8
    elif field == "dataset":
        ref["dataset"] = {"n_epochs": 1}
    elif field == "user_split":
        ref["user_split"] = "other"
    else:
        ref["scopes"] = {**ref["scopes"], "fit_scope": "per-subject"}
    with pytest.raises(ValueError, match="ESFR"):
        E.esfr(fm, ref, fm, ref)
