"""P7 contamination auditor on committed real Hugging Face card snapshots (docs/V2_FM_PLAN.md §2.7).

Fully offline: every card is a byte-exact copy of the 2026-12-19 fetch in tests/fixtures/hf_cards/.
Error paths use copies of those real snapshots with one field edited in tmp_path (the NC-E rule).
"""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from eeg_nullcheck import errors
from eeg_nullcheck.builders._common import offline
from eeg_nullcheck.core.verdicts import State
from eeg_nullcheck.fm import contamination as c

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "hf_cards"
MANIFEST_SHA256 = "38af8f97d31a37c7c30bf5848c3c8d6a1a5a8bc0f49630100deb6b407c61bf3e"

COMMITS = {
    "biot-pretrained-shhs-prest-18chs": "499cd87f693b17809804378212bf38ca7f671b2f",
    "biot-pretrained-six-datasets-18chs": "ea9660f7ff925c551c56142a0f469ed75eef861d",
    "braindecode-bendr": "c8065b74b372be3f3a941872010dc5178c951f51",
    "cbramod-pretrained": "f97752d786867c45e8da6a18c22d2ed542592b6e",
    "eegpt-pretrained": "219dd7b2d1e294007ea88b0a4dfec73b90bd2b6e",
    "EEGX": "c5920117ed3b923221ec741aba7177f86f2fed55",
    "labram-pretrained": "c644177b77f70f46705897482d5e47f91bdcdc3a",
    "Labram": "014817361085e4277e1b2a5638cf1192ddb59938",
    "mirepnet-pretrained": "34af751b8acb937f30771c38d44c853bb011db79",
    "neurorvq-eeg-pretrained": "56ce74ce061428ec7829a648c29a462e8ca254ff",
    "REVE": "8d9dc98c5a902b9ef2b812e2318bf47992403193",
    "samba-2s-pretrained": "8bec15ce19c3fab2089c966d175f2faef1b6f3b0",
    "signal-jepa": "d7ce10fd888f1ea167bc587d8a9cc702c7ad9adb",
    "STEEGFormer-base": "150c4156e07b31b095ac8c921cc7a744c94aead3",
    "ZUNA": "5643b36d7c61b8b4284fe5332b405653242ac631",
}

TARGETS = ("ds004504", "BNCI2014_001", "Lee2019_MI")
R, A, G, NA = State.RED, State.AMBER, State.GREEN, State.NA
# Pre-registered in docs/V2_FM_PLAN.md §2.5 (D-A, D-B, D-C), from card text, before this code existed.
MATRIX = {
    "labram-pretrained": (A, A, A),
    "eegpt-pretrained": (G, G, G),
    "signal-jepa": (G, G, R),
    "STEEGFormer-base": (A, R, A),
    "mirepnet-pretrained": (G, G, R),
    "cbramod-pretrained": (G, G, G),
    "braindecode-bendr": (G, G, G),
    "ZUNA": (A, A, A),
    "biot-pretrained-six-datasets-18chs": (A, A, A),
    "neurorvq-eeg-pretrained": (A, A, A),
    "EEGX": (A, A, A),
    "samba-2s-pretrained": (A, A, A),
    "Labram": (NA, NA, NA),
    "REVE": (NA, NA, NA),
}


def card(name, fix=FIX):
    return c.load_offline(f"braindecode/{name}", fix)


def rules(result):
    return {t["rule"] for t in result.metrics["triggers"]}


# ------------------------------------------------------------------ fixture integrity
def test_manifest_pinned_and_every_file_matches():
    manifest = FIX / "SHA256SUMS"
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == MANIFEST_SHA256
    lines = manifest.read_text().splitlines()
    assert len(lines) == 2 * len(COMMITS)
    for line in lines:
        digest, rel = line.split("  ", 1)
        assert hashlib.sha256((FIX / rel).read_bytes()).hexdigest() == digest, rel


@pytest.mark.parametrize("name", sorted(COMMITS))
def test_snapshot_commit_pins(name):
    facts = card(name)
    assert facts.commit_sha == COMMITS[name]
    assert facts.source == "offline"


# ------------------------------------------------------------------ the 42-check matrix
@pytest.mark.parametrize("name", sorted(MATRIX))
def test_verdict_matrix(name):
    facts = card(name)
    got = tuple(c.audit_card(facts, t).verdict.state for t in TARGETS)
    assert got == MATRIX[name]


def test_matrix_is_42_checks():
    assert len(MATRIX) * len(TARGETS) == 42


# ------------------------------------------------------------------ golden facts and triggers
def test_labram_private_and_incomplete():
    f = card("labram-pretrained")
    assert f.datasets[:3] == ("BCIC-IV-1", "Emobrain", "WAY-EEG-GAL") and len(f.datasets) == 18
    assert [r.id for r in f.rows if r.is_private] == ["private:LaBraM-self-collected-EEG"]
    assert f.incomplete_list
    assert f.nonrelease_terms == (("private:LaBraM-self-collected-EEG", "not released"),
                                  ("private:LaBraM-self-collected-EEG", "self-collected"))
    assert rules(c.audit_card(f, "ds004504")) == {"A2", "A3", "A4"}


def test_signal_jepa_lee2019_red_and_cohort_and_notes_verbatim():
    f = card("signal-jepa")
    assert f.datasets == ("nm000338", "nm000323", "nm000273")
    res = c.audit_card(f, "Lee2019_MI")
    assert res.verdict.state == R and rules(res) == {"R1", "A1"}
    assert any("subjects 1-40" in n for n in res.notes)          # owner Q4: printed, never used
    assert c.audit_card(f, "BNCI2014_001").verdict.state == G


def test_steegformer_bnci_red_with_session_note():
    f = card("STEEGFormer-base")
    res = c.audit_card(f, "BNCI2014_001")
    assert res.verdict.state == R
    assert any(t["rule"] == "R1" and "nm000139" in t["detail"] for t in res.metrics["triggers"])
    assert any("official training session only" in n for n in res.notes)
    assert [(r.id, r.subset_ids) for r in f.rows if r.subset_ids] == [("Kaya2018", ("nm000137",)),
                                                                     ("SparrKULee", ("nm000238",))]


def test_mirepnet_red_on_lee_green_on_bnci_despite_note():
    f = card("mirepnet-pretrained")
    assert c.audit_card(f, "Lee2019_MI").verdict.state == R
    res = c.audit_card(f, "BNCI2014_001")
    assert res.verdict.state == G
    assert any("were NOT used for these weights" in n for n in res.notes)


def test_biot_base_chain_resolved_offline():
    f = card("biot-pretrained-six-datasets-18chs")
    assert [(b.repo, b.commit_sha) for b in f.base_chain] == [
        ("braindecode/biot-pretrained-shhs-prest-18chs", COMMITS["biot-pretrained-shhs-prest-18chs"])]
    assert f.nonrelease_terms == (("PREST", "private"), ("IIIC", "on request"))
    assert rules(c.audit_card(f, "ds004504")) == {"A3", "A7"}


def test_zuna_external_base_unresolved_and_incomplete():
    f = card("ZUNA")
    assert f.unresolved_base == ("Zyphra/ZUNA1.1",) and f.incomplete_list
    assert rules(c.audit_card(f, "ds004504")) == {"A4", "A6"}


def test_architecture_only_cards_are_na():
    for name in ("Labram", "REVE"):
        f = card(name)
        assert f.weights == () and not f.training_section
        assert c.audit_card(f, "ds004504").verdict.reason == "no pretrained weights in this repo"


def test_umbrella_corpus_contains_target_is_red():
    res = c.audit_card(card("cbramod-pretrained"), "TUAB")
    assert res.verdict.state == R and rules(res) == {"R2"}


def test_outside_mentions_are_information_only():
    # EEGPT names BCIC-IV-2a only in downstream prose, outside the training-data section.
    res = c.audit_card(card("eegpt-pretrained"), "BCIC-IV-2a")
    assert res.verdict.state == G
    assert res.metrics["outside_mentions"] == [("bcic-iv-2a", 29), ("bcic-iv-2a", 30), ("bcic-iv-2a", 37)]


def test_alias_map_has_no_speculative_aliases():
    # owner Q3: BCIC-IV-2a is not an alias of BNCI2014_001
    assert c.target("BNCI2014_001").same == frozenset({"bnci2014_001", "nm000139"})
    assert c.target("ds004504").same == frozenset({"ds004504"})               # no derived on004504


def test_result_is_json_serialisable_and_carries_non_claims():
    res = c.audit_card(card("signal-jepa"), "Lee2019_MI")
    blob = json.dumps(res.metrics)
    assert res.probe == "P7" and res.metrics["non_claims"] == c.NON_CLAIMS_P7
    assert COMMITS["signal-jepa"] in blob


# ------------------------------------------------------------------ error paths on edited real copies
def _copy(tmp_path, name):
    src = next(FIX.glob(f"{name}@*"))
    dst = tmp_path / src.name
    shutil.copytree(src, dst)
    return dst


def test_table_header_change_raises(tmp_path):
    d = _copy(tmp_path, "labram-pretrained")
    p = d / "README.md"
    p.write_text(p.read_text().replace("| Dataset | Stage | Modality |", "| Dataset | Phase | Modality |", 1))
    with pytest.raises(errors.CardFormatChanged):
        card("labram-pretrained", tmp_path)


def test_api_datasets_disagreeing_with_readme_raises(tmp_path):
    d = _copy(tmp_path, "cbramod-pretrained")
    api = json.loads((d / "api.json").read_text())
    api["cardData"]["datasets"] = ["TUEG", "TUAB"]
    (d / "api.json").write_text(json.dumps(api))
    with pytest.raises(errors.CardRevisionMismatch):
        card("cbramod-pretrained", tmp_path)


def test_folder_sha_must_match_api_sha(tmp_path):
    d = _copy(tmp_path, "cbramod-pretrained")
    d.rename(tmp_path / "cbramod-pretrained@000000000000")
    with pytest.raises(errors.CardRevisionMismatch):
        card("cbramod-pretrained", tmp_path)


def test_missing_snapshot_raises(tmp_path):
    with pytest.raises(errors.MissingDataError):
        card("cbramod-pretrained", tmp_path)


def test_removed_datasets_key_is_amber(tmp_path):
    d = _copy(tmp_path, "cbramod-pretrained")
    p = d / "README.md"
    p.write_text(p.read_text().replace("datasets:\n- TUEG\n", "", 1))
    api = json.loads((d / "api.json").read_text())
    del api["cardData"]["datasets"]
    (d / "api.json").write_text(json.dumps(api))
    res = c.audit_card(card("cbramod-pretrained", tmp_path), "ds004504")
    assert res.verdict.state == A and rules(res) == {"A5"}


def test_removed_training_section_marker_is_amber(tmp_path):
    d = _copy(tmp_path, "cbramod-pretrained")
    p = d / "README.md"
    p.write_text(p.read_text().replace(c.MARKER, "", 1))
    res = c.audit_card(card("cbramod-pretrained", tmp_path), "ds004504")
    assert res.verdict.state == A and rules(res) == {"A5"}


def test_removed_weight_files_is_na(tmp_path):
    d = _copy(tmp_path, "signal-jepa")
    api = json.loads((d / "api.json").read_text())
    api["siblings"] = [s for s in api["siblings"] if not s["rfilename"].endswith(c.WEIGHT_SUFFIXES)]
    (d / "api.json").write_text(json.dumps(api))
    assert c.audit_card(card("signal-jepa", tmp_path), "Lee2019_MI").verdict.state == NA


# ------------------------------------------------------------------ network allowlist and SHA sandwich
@pytest.mark.parametrize("url", [
    "https://huggingface.co/braindecode/signal-jepa/raw/d7ce10fd888f1ea167bc587d8a9cc702c7ad9adb/README.md",
    "https://huggingface.co/braindecode/signal-jepa/resolve/main/model.safetensors",
    "https://huggingface.co/Zyphra/ZUNA1.1/raw/main/README.md",
    "https://huggingface.co/api/models/Zyphra/ZUNA1.1",
    "http://huggingface.co/api/models/braindecode/signal-jepa",
    "https://huggingface.co/api/models?author=braindecode",
])
def test_url_allowlist_rejects(url):
    with pytest.raises(errors.CardNotAllowlisted):
        c.check_url(url)


def test_url_allowlist_accepts_the_two_card_endpoints():
    for url in c.card_urls("braindecode/signal-jepa"):
        c.check_url(url)


def _serve_snapshot(name, shas):
    """Getter answering from the committed real snapshot; the API sha follows `shas` call by call."""
    d = next(FIX.glob(f"{name}@*"))
    api = json.loads((d / "api.json").read_text())
    calls = []

    def get(url):
        calls.append(url)
        if url.endswith("README.md"):
            return (d / "README.md").read_bytes()
        return json.dumps({**api, "sha": shas[sum(1 for u in calls if "/api/" in u) - 1]}).encode()

    return get, calls


def test_sha_sandwich_accepts_stable_card_and_matches_offline():
    sha = COMMITS["signal-jepa"]
    get, calls = _serve_snapshot("signal-jepa", [sha, sha])
    live = c.fetch_live("braindecode/signal-jepa", get)
    assert live.source == "live" and live.fetched_utc is not None
    assert live.commit_sha == sha and live.rows == card("signal-jepa").rows
    assert all(c.URL_RE.match(u) for u in calls) and len(calls) == 3


def test_sha_sandwich_rejects_card_changed_mid_fetch():
    get, _ = _serve_snapshot("signal-jepa", [COMMITS["signal-jepa"], "0" * 40])
    with pytest.raises(errors.CardRevisionMismatch):
        c.fetch_live("braindecode/signal-jepa", get)


def test_fetch_refuses_other_namespace_before_any_request():
    calls = []
    with pytest.raises(errors.CardNotAllowlisted):
        c.fetch_live("Zyphra/ZUNA1.1", lambda u: calls.append(u) or b"")
    assert calls == []


def test_offline_mode_opens_no_socket():
    with offline():
        for name in MATRIX:
            card(name)


def test_new_error_codes():
    assert [cls.code for cls in (errors.CardNotAllowlisted, errors.CardRevisionMismatch, errors.CardFormatChanged,
                                 errors.EmbeddingProvenanceError, errors.NullCacheCorrupt)] == [
        "NC-E013", "NC-E014", "NC-E015", "NC-E016", "NC-E017"]
    assert all(issubclass(cls, errors.NullCheckError) for cls in (errors.CardNotAllowlisted,
               errors.CardRevisionMismatch, errors.CardFormatChanged, errors.EmbeddingProvenanceError,
               errors.NullCacheCorrupt))
