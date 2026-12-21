"""Module C census machinery (NC-V2-001, docs/V2_PREREG_PACKET.md §6), data-free. No FM score is computed.

Inputs are real committed files or exact copies of them:
- the six v1.0 classical reports in results/demo/, which are not blind (packet §7);
- the signed packet, manifest, oracle and P7 card fixtures;
- the three MIRepNet `.skipped.json` records, rebuilt byte for byte from the signed manifest and checked against its
  SHA-256.

The census's audit step is a stand-in that returns copies of those classical reports (FM slots get the dataset's
psd-lr report, in tmp only). It runs no probe and computes nothing. Error paths change single fields in tmp copies
(CLAUDE.md §1). Running the real audits on real data is the live census, which these tests never start.
"""

import ast
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from eeg_nullcheck.core.verdicts import State, Verdict
from eeg_nullcheck.errors import CardRevisionMismatch, EmbeddingProvenanceError, NullCheckError
from eeg_nullcheck.fm import census as C
from eeg_nullcheck.fm import contamination, embeddings, harness
from eeg_nullcheck.probes.result import AuditResult, ProbeResult

REPO = Path(__file__).resolve().parents[2]
MANIFEST = json.loads((REPO / C.MANIFEST).read_text())
STEM = {ds: MANIFEST["datasets"][ds]["export_dir"] for ds in C.DATASETS}


# --------------------------------------------------------------------------------------------- helpers
def v1(stem, est):
    return json.loads((REPO / C.V1_ROOT / stem / est / C.REPORT).read_text())


def as_result(d):
    """Rebuild the locked AuditResult whose to_dict() is the given (real) report."""
    probes = {k: ProbeResult(v["probe"], Verdict(State(v["verdict"]["state"]), v["verdict"]["reason"]), v["metrics"],
                             v["null"], v["notes"], v["n_convergence_warnings"], v["runtime_s"])
              for k, v in d["probes"].items()}
    return AuditResult(d["dataset"], d["provenance"], d["scopes"], d["estimator"], d["user_split"], d["headline"],
                       d["honest"], probes, State(d["summary_state"]), d["not_scored"], d["oracle"], d["deviations"],
                       d["created"])


def skipped_bytes(f):
    """A MIRepNet .skipped.json rebuilt from the signed manifest (its SHA-256 is asserted)."""
    rec = {k: f[k] for k in ("container_sha256", "dataset_id", "model", "reason", "status")}
    rec["revision"] = MANIFEST["models"][f["model"]]["revision"]
    data = (json.dumps(rec, indent=2, sort_keys=True) + "\n").encode()
    assert hashlib.sha256(data).hexdigest() == f["sha256"]
    return data


def fixture_get(url):
    """P7 getter that serves the committed card snapshots (the pinned live bytes) for the two allowlisted URLs."""
    contamination.check_url(url)
    name = url.split("braindecode/", 1)[1].split("/", 1)[0]
    (d,) = (REPO / C.FIXTURES).glob(f"{name}@*")
    return (d / ("api.json" if "/api/models/" in url else "README.md")).read_bytes()


def fit_log(disjoint=True):
    return [{"probe": "P2", "fold": "f0", "n_fit": 4, "n_predict": 2, "disjoint": disjoint,
             "fit_rows_sha256": "0" * 64, "predict_rows_sha256": "1" * 64}]


class StandIn:
    """Hooks for the census: build/verify/run_audit stand-ins that record calls and return copies of v1.0 reports."""

    def __init__(self, edit=None, verify_error=None, fail_after=None, disjoint=True):
        self.edit, self.verify_error, self.fail_after, self.disjoint = edit, verify_error, fail_after, disjoint
        self.calls, self.verified, self.built = [], [], []

    def build(self, cfg):
        ds_id = next(ds for ds, s in STEM.items() if cfg.name == f"{s}.yaml")
        self.built.append(ds_id)
        return SimpleNamespace(dataset_id=ds_id), ds_id

    def container_sha256(self, ds):
        return MANIFEST["datasets"][ds.dataset_id]["container_sha256"]

    def verify(self, npz, ds, *, expected_sha256, card):
        self.verified.append(npz.name)
        assert card.commit_sha in npz.name or card.commit_sha[:12] in npz.name
        if self.verify_error is not None:
            raise self.verify_error
        return {"npz_sha256": expected_sha256, "container_sha256": self.container_sha256(ds), "checks": ["all"]}

    def run_audit(self, ds, estimator, *, fit_scope, probes, n_jobs, record_fits, p6_cache_dir, progress, stream):
        assert n_jobs == 1 and record_fits
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise RuntimeError("process killed")
        text = repr(estimator)
        est = "ts-lr" if "Covariances" in text else "psd-lr"  # FM slots reuse the psd-lr report (tmp only)
        kind = "fm" if "FrozenEmbedding" in text else "classical"
        self.calls.append((ds.dataset_id, kind, est, fit_scope, tuple(probes) if probes != "all" else "all"))
        d = v1(STEM[ds.dataset_id], est)
        if fit_scope == "pooled":  # the shape of a P3-only pooled report (owner Q6)
            d["scopes"]["fit_scope"] = "pooled"
            d["probes"] = {"P3": d["probes"]["P3"]}
        if self.edit is not None:
            self.edit(ds.dataset_id, kind, est, fit_scope, d)
        prov = {"schema": "nullcheck-v2-harness/1", "p6_cache": [{"probe": "P6/eog", "status": "miss"}],
                "fit_log": fit_log(self.disjoint)}
        return as_result(d), prov

    def hooks(self, stream):
        return C.Hooks(build=self.build, verify=self.verify, run_audit=self.run_audit,
                       container_sha256=self.container_sha256, get=fixture_get, stream=stream)


@pytest.fixture(scope="module")
def pins():
    return C.load_pins(REPO)


def make_plan(pins):
    manifest, p = pins
    return C.assemble_plan(manifest, p, [{k: f[k] for k in ("file", "sha256", "kind", "dataset_id", "model")}
                                         for f in manifest["files"]], C.v1_reports(REPO, manifest), {})


def data_dir(tmp_path):
    emb = tmp_path / "data" / "embeddings"
    emb.mkdir(parents=True, exist_ok=True)
    for f in MANIFEST["files"]:
        if f["kind"] == "skipped":
            (emb / f["file"]).write_bytes(skipped_bytes(f))
    return tmp_path / "data"


def census(tmp_path, pins, standin, capsys=None):
    out = tmp_path / "census"
    result = C.run_census(REPO, data_dir(tmp_path), out, standin.hooks(sys.stderr), blocked=tmp_path / "BLOCKED.md",
                          p6_cache=tmp_path / "p6", plan=make_plan(pins))
    return out, result


def mirror(tmp_path):
    """Copy of every repository file load_pins and v1_reports read."""
    import shutil

    root = tmp_path / "repo"
    rels = [C.PACKET, C.MANIFEST, C.RUNLOG, C.LOCK_FILE, *map(Path, MANIFEST["repo_files"])]
    rels += [Path(line.split("  ", 1)[1]) for line in (REPO / C.LOCK_FILE).read_text().splitlines()[1:]]
    for rel in rels:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, root / rel)
    shutil.copytree(REPO / C.FIXTURES, root / C.FIXTURES, dirs_exist_ok=True)
    shutil.copytree(REPO / C.V1_ROOT, root / C.V1_ROOT, dirs_exist_ok=True)
    return root


def flip(path):
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x01
    path.write_bytes(bytes(data))


# --------------------------------------------------------------------------------------------- rule 1: pins
def test_real_repository_pins_and_frozen_scope(pins):
    manifest, p = pins
    assert p["packet"]["sha256"] == C.SIGNED_PACKET_SHA256
    assert C.SIGNED_PACKET_SHA256 == "1388c0cf74958a72775aa01592c29a8b556e64bc6fbd57fc8d5463c3afa50ac6"
    assert p["manifest"]["sha256"] == C.MANIFEST_SHA256
    assert p["oracle"]["gate"] == "# gate: 2" and p["oracle"]["oracle_sha256"] == harness.oracle_sha256()
    assert p["repo_files"]["src/eeg_nullcheck/fm/models.yaml"] == ("567c38c2e3477a658d5422783d87b999f4a8c0de734b09e"
                                                                   "2371faa5674670d6c")
    assert len(manifest["files"]) == 18
    plan = make_plan(pins)
    units = plan["units"]
    assert plan["counts"] == {"rows": 24, "audited": 21, "p7_only": 3, "pooled": 12, "units": 36}
    order = [u["dataset_id"] for u in units]
    assert order == sorted(order, key=C.DATASETS.index)  # dataset-major
    for ds in C.DATASETS:
        eids = [u["estimator_id"] for u in units if u["dataset_id"] == ds and not u["kind"].startswith("pooled")]
        assert eids[:2] == ["ts-lr", "psd-lr"] and len(eids) == 8
    pooled = [u for u in units if u["kind"].startswith("pooled")]
    assert {u["dataset_id"] for u in pooled} == {"BNCI2014_001", "Lee2019_MI"}
    assert all(u["fit_scope"] == "pooled" and u["probes"] == ["P3"] for u in pooled)
    assert sum(u["kind"] == "pooled_classical" and u["estimator_id"] == "psd-lr" for u in pooled) == 2
    assert plan["execution"]["n_jobs"] == 1
    assert len({u["key_sha256"] for u in units}) == 36


@pytest.mark.parametrize("rel", [
    "docs/V2_PREREG_PACKET.md", "docs/V2_PREREG_MANIFEST.json", "src/eeg_nullcheck/fm/models.yaml",
    "src/eeg_nullcheck/fm/aliases.yaml", "eval/LOCK.sha256", "src/eeg_nullcheck/probes/p2_resplit.py",
    "tests/fixtures/hf_cards/signal-jepa@d7ce10fd888f/README.md",
    "results/demo/lee2019_mi/ts-lr/nullcheck-report.json",
])
def test_any_drifted_pin_stops_the_census(tmp_path, rel):
    root = mirror(tmp_path)
    manifest, _ = C.load_pins(root)
    C.v1_reports(root, manifest)
    flip(root / rel)
    with pytest.raises(C.PinDrift, match="census pin"):
        C.load_pins(root)
        C.v1_reports(root, manifest)


def test_packet_hash_must_be_recorded_in_runlog(tmp_path):
    root = mirror(tmp_path)
    log = root / C.RUNLOG
    log.write_text(log.read_text().replace(C.SIGNED_PACKET_SHA256, "<removed>"))
    with pytest.raises(C.PinDrift, match="RUNLOG"):
        C.load_pins(root)


def test_pin_drift_is_a_numbered_nullcheck_error():
    assert issubclass(C.PinDrift, NullCheckError)  # CLAUDE.md §1: a hash-mismatched file stops the run


def test_data_files_every_byte_pinned_nothing_extra(tmp_path):
    files = [f for f in MANIFEST["files"] if f["kind"] == "skipped"]
    emb = data_dir(tmp_path) / "embeddings"
    assert len(C.check_data_files(emb, files)) == 3
    (emb / "unlisted.npz").write_bytes(skipped_bytes(files[0]))
    with pytest.raises(C.PinDrift, match="outside the signed manifest"):
        C.check_data_files(emb, files)
    (emb / "unlisted.npz").unlink()
    flip(emb / files[1]["file"])
    with pytest.raises(C.PinDrift, match="drift"):
        C.check_data_files(emb, files)
    (emb / files[1]["file"]).unlink()
    with pytest.raises(C.PinDrift, match="missing"):
        C.check_data_files(emb, files)


def test_npz_sidecar_must_hold_the_pinned_hash(tmp_path):
    f = next(f for f in MANIFEST["files"] if f["kind"] == "skipped")
    emb = data_dir(tmp_path) / "embeddings"
    rec = {**f, "kind": "npz"}  # sidecar rule, exercised on real bytes whose SHA-256 the manifest pins
    for other in emb.iterdir():
        if other.name != f["file"]:
            other.unlink()
    (emb / f"{f['file']}.sha256").write_text(f"{'0' * 64}  {f['file']}\n")
    with pytest.raises(C.PinDrift, match="sha256 does not hold"):
        C.check_data_files(emb, [rec])
    (emb / f"{f['file']}.sha256").write_text(f"{f['sha256']}  {f['file']}\n")
    assert C.check_data_files(emb, [rec])[0]["sha256"] == f["sha256"]


def test_resume_refuses_a_different_plan(tmp_path, pins):
    out = tmp_path / "census"
    plan = make_plan(pins)
    sha = C.write_or_check_plan(out, plan)
    assert C.write_or_check_plan(out, plan) == sha
    changed = copy.deepcopy(plan)
    changed["units"][3]["sha256"] = "0" * 64
    with pytest.raises(C.PlanChanged, match="scope cannot change"):
        C.write_or_check_plan(out, changed)


# --------------------------------------------------------------------------------------------- rule 9: lock, atomicity
def test_lock_is_exclusive_and_released(tmp_path):
    with C.census_lock(tmp_path) as lock:
        info = json.loads(lock.read_text())
        assert info["pid"] > 0 and info["host"]
        with pytest.raises(C.CensusLocked, match="is running"), C.census_lock(tmp_path):
            pass
    assert not (tmp_path / "census.lock").exists()
    with pytest.raises(ZeroDivisionError), C.census_lock(tmp_path):
        1 / 0  # noqa: B018
    assert not (tmp_path / "census.lock").exists()


def test_stale_lock_is_reported_not_removed(tmp_path):
    proc = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True,
                          check=True)
    import socket

    lock = tmp_path / "census.lock"
    lock.write_text(json.dumps({"pid": int(proc.stdout), "host": socket.gethostname()}))
    with pytest.raises(C.CensusLocked, match="stale"), C.census_lock(tmp_path):
        pass
    assert lock.exists()


def test_atomic_write_leaves_no_temporary(tmp_path):
    sha = C.atomic_write(tmp_path / "a" / "x.json", b"{}\n")
    assert sha == hashlib.sha256(b"{}\n").hexdigest()
    assert [p.name for p in (tmp_path / "a").iterdir()] == ["x.json"]


def test_unit_report_uses_the_v1_writer_byte_for_byte(tmp_path):
    src = REPO / C.V1_ROOT / "bnci2014_001" / "ts-lr" / C.REPORT
    sha = C.atomic_report(as_result(json.loads(src.read_text())), tmp_path / C.REPORT)
    assert sha == hashlib.sha256(src.read_bytes()).hexdigest()
    assert sorted(p.name for p in tmp_path.iterdir()) == [C.REPORT]


def test_existing_lock_stops_run_census_before_anything(tmp_path, pins):
    out = tmp_path / "census"
    out.mkdir()
    (out / "census.lock").write_text(json.dumps({"pid": 1, "host": "another-host"}))
    s = StandIn()
    with pytest.raises(C.CensusLocked, match="another host"):
        census(tmp_path, pins, s)
    assert s.calls == [] and sorted(p.name for p in out.iterdir()) == ["census.lock"]


def test_resume_recomputes_only_incomplete_units(tmp_path, pins):
    s = StandIn(fail_after=4)
    with pytest.raises(RuntimeError, match="process killed"):
        census(tmp_path, pins, s)
    out = tmp_path / "census"
    assert not (out / "census.lock").exists()
    plan = json.loads((out / "plan.json").read_text())
    plan_sha = embeddings.sha256_file(out / "plan.json")
    done = [u["key"] for u in plan["units"] if C.unit_complete(out, u, plan_sha)]
    assert done == ["ds004504/ts-lr", "ds004504/psd-lr", "ds004504/fm_cbramod-pretrained@f97752d78686",
                    "ds004504/fm_eegpt-pretrained@219dd7b2d1e2"]
    killed = C.unit_dir(out, plan["units"][4])
    assert killed.exists() and not (killed / "done.json").exists()

    # a report changed after done.json, and a unit missing done.json, both count as incomplete
    second = C.unit_dir(out, plan["units"][1])
    (second / C.REPORT).write_text((second / C.REPORT).read_text().replace('"RED"', '"GREEN"', 1))
    (C.unit_dir(out, plan["units"][3]) / "done.json").unlink()
    p7_before = {p.name: p.read_bytes() for p in (out / "units" / "_p7").iterdir()}

    s2 = StandIn()
    _, result = census(tmp_path, pins, s2)
    keys = [(c[0], c[1], c[2]) for c in s2.calls]
    assert keys[:3] == [("ds004504", "classical", "psd-lr"), ("ds004504", "fm", "psd-lr"),
                        ("ds004504", "fm", "psd-lr")]  # units 2, 4 and 5 again; units 1 and 3 kept
    assert len(s2.calls) == 33 - 2  # 36 units - 3 skipped rows - 2 complete
    assert {p.name: p.read_bytes() for p in (out / "units" / "_p7").iterdir()} == p7_before  # P7 not fetched again
    assert len(result["rows"]) == 24


def test_p7_is_fetched_once_per_card_and_replayed(tmp_path, pins):
    urls = []

    def counting(url):
        urls.append(url)
        return fixture_get(url)

    plan = make_plan(pins)
    out = tmp_path / "census"
    facts = C.p7_stage(plan, out, counting)
    assert set(facts) == {*C.FM_ROSTER, *C.SKIPPED_ROSTER}
    n = len(urls)
    assert n == 3 * 6  # metadata, README, metadata (SHA sandwich) per card; no roster card has a braindecode base
    again = C.p7_stage(plan, out, counting)
    assert len(urls) == n and {k: v.readme_sha256 for k, v in again.items()} == {
        k: v.readme_sha256 for k, v in facts.items()}
    rec = json.loads((out / "units" / "_p7" / "signal-jepa.json").read_text())
    assert rec["p7"]["Lee2019_MI"]["verdict"]["state"] == "RED"
    assert rec["p7"]["BNCI2014_001"]["verdict"]["state"] == "GREEN"


def test_changed_card_stops_p7(tmp_path, pins):
    plan = make_plan(pins)
    plan["p7"]["cards"][0]["readme_sha256"] = "0" * 64
    with pytest.raises(CardRevisionMismatch, match="pinned"):
        C.p7_stage(plan, tmp_path, fixture_get)
    plan = make_plan(pins)
    plan["p7"]["expected"]["signal-jepa"]["Lee2019_MI"]["state"] = "GREEN"
    with pytest.raises(CardRevisionMismatch, match="pre-registered"):
        C.p7_stage(plan, tmp_path / "b", fixture_get)


# --------------------------------------------------------------------------------------------- rule 2: NC-E016
def test_nc_e016_stops_the_census_uncaught(tmp_path, pins):
    s = StandIn(verify_error=EmbeddingProvenanceError("frozen-embedding check 'epoch_sha256' failed: 1 epochs differ"))
    with pytest.raises(EmbeddingProvenanceError, match="NC-E016"):
        census(tmp_path, pins, s)
    out = tmp_path / "census"
    assert s.verified == ["ds004504__cbramod-pretrained@f97752d78686.npz"]
    assert [c[1] for c in s.calls] == ["classical", "classical"]  # no audit after the failed verify()
    fm_dir = out / "units" / "ds004504" / "fm_cbramod-pretrained@f97752d78686"
    assert not (fm_dir / "done.json").exists() and not (fm_dir / C.REPORT).exists()
    assert not (out / "census.lock").exists() and not (out / "census.json").exists()


def test_verify_runs_before_every_fm_unit_task_and_pooled(tmp_path, pins):
    s = StandIn()
    census(tmp_path, pins, s)
    assert len(s.verified) == 15 + 10
    assert sum(c[1] == "fm" for c in s.calls) == 25


def test_production_hooks_are_the_real_verify_and_harness():
    h = C.Hooks(build=lambda p: None)
    assert h.verify is embeddings.verify and h.run_audit is harness.run_audit
    assert h.get is contamination.http_get and h.container_sha256 is embeddings.container_sha256


def test_census_module_never_catches_nullcheck_errors():
    tree = ast.parse((REPO / "src" / "eeg_nullcheck" / "fm" / "census.py").read_text())
    allowed = {"FileExistsError", "OSError", "ValueError", "ProcessLookupError", "PermissionError"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            assert node.type is not None, "bare except"
            names = {n.id for n in ast.walk(node.type) if isinstance(n, ast.Name)}
            assert names <= allowed, f"line {node.lineno} catches {names}"


def test_container_drift_stops_before_any_unit(tmp_path, pins):
    s = StandIn()
    s.container_sha256 = lambda ds: "0" * 64
    with pytest.raises(C.PinDrift, match="container"):
        census(tmp_path, pins, s)
    assert s.calls == []


# --------------------------------------------------------------------------------------------- rule 6
@pytest.fixture
def pair():
    a = v1("bnci2014_001", "ts-lr")
    return copy.deepcopy(a), a


def test_rule6_identical_reports_pass_with_ignored_fields_side_by_side(pair):
    census_r, ref = pair
    census_r["created"] = "2027-01-01T00:00:00+00:00"
    census_r["oracle"].update(n_jobs=4, python="9.9", version="1.0.0")
    census_r["probes"]["P2"]["runtime_s"] = 1e9
    census_r["estimator"] = "Pipeline(...)"
    census_r["provenance"]["mne_version"] = "0"
    r = C.compare_reports(census_r, ref)
    assert r["passed"] and r["n_differences"] == 0 and r["n_values_compared"] > 1000
    assert r["ignored"]["created"] == {"census": "2027-01-01T00:00:00+00:00", "v1": ref["created"]}
    assert r["ignored"]["oracle.n_jobs"]["census"] == 4 and "probes.P2.runtime_s" in r["ignored"]
    assert "headline.runtime_s" in r["ignored"]


def test_rule6_every_v1_report_matches_itself():
    for ds in C.DATASETS:
        for est in C.CLASSICAL:
            d = v1(STEM[ds], est)
            assert C.compare_reports(copy.deepcopy(d), d)["passed"]


def test_rule6_float_tolerance_is_1e_6_absolute(pair):
    census_r, ref = pair
    census_r["honest"]["honest"] += 9e-7
    assert C.compare_reports(census_r, ref)["passed"]
    census_r["honest"]["honest"] += 2e-6
    r = C.compare_reports(census_r, ref)
    assert not r["passed"] and r["first_difference"]["path"] == "honest.honest"
    assert "1e-06" in r["first_difference"]["rule"]


def test_rule6_null_values_are_floats_too(pair):
    census_r, ref = pair
    census_r["probes"]["P5"]["null"][7] += 1e-5
    r = C.compare_reports(census_r, ref)
    assert r["first_difference"]["path"] == "probes.P5.null.7"


@pytest.mark.parametrize(("text", "ok"), [
    ("gap -0.3 pp (CI low -1.7 pp)", True),
    ("gap -0.4 pp (CI low -1.6 pp)", True),      # one unit in the last printed digit
    ("gap -0.2 pp (CI low -1.8 pp)", True),
    ("gap -0.5 pp (CI low -1.7 pp)", False),     # two units
    ("gap -0.30 pp (CI low -1.7 pp)", False),    # different printed precision
    ("gap -0.3 pp (CI high -1.7 pp)", False),    # text differs
    ("gap -0.3 pp", False),                      # number count differs
])
def test_rule6_masked_numbers(text, ok):
    assert (C.compare_masked(text, "gap -0.3 pp (CI low -1.7 pp)") is None) is ok


def test_rule6_masked_numbers_keep_identifiers_exact():
    assert C.compare_masked("P1 and P6 at p=0.0050", "P1 and P6 at p=0.0051") is None
    assert C.compare_masked("P1 and P6 at p=0.0050", "P2 and P6 at p=0.0050") is not None
    assert C.compare_masked("NC-E016 at 1.5e-06", "NC-E016 at 1.6e-06") is None


def test_rule6_masked_rule_applies_to_reason_notes_deviations(pair):
    census_r, ref = pair
    census_r["probes"]["P2"]["verdict"]["reason"] = "gap -0.4 pp (CI low -1.6 pp)"
    census_r["probes"]["P6"]["metrics"]["families"]["eog"]["reason"] = "eog alone beats chance: 0.529 (p=0.0051)"
    assert C.compare_reports(census_r, ref)["passed"]
    census_r["deviations"] = ["resampled 1 subject"]
    r = C.compare_reports(census_r, ref)
    assert r["first_difference"] == {"path": "deviations", "rule": "list length", "census": 1, "v1": 0}
    census_r["deviations"] = []
    census_r["honest"]["honest_split"] = "cross-session (8 folds)"  # not a masked field: exact
    assert C.compare_reports(census_r, ref)["first_difference"]["rule"] == "exact"


@pytest.mark.parametrize(("path", "value", "rule"), [
    (("summary_state",), "AMBER", "exact"),
    (("probes", "P2", "verdict", "state"), "AMBER", "exact"),
    (("headline", "n_tested"), 2591, "exact"),
    (("headline", "n_tested"), 2592.0, "type"),
    (("oracle", "locked_config_sha256"), "0" * 64, "exact"),
    (("oracle", "seed"), 1, "exact"),
    (("provenance", "manifest"), "data/OTHER.sha256", "exact"),
    (("probes", "P5", "metrics", "processing"), "other", "exact"),
    (("honest", "gap_pp"), None, "type"),
])
def test_rule6_exact_fields_and_types(pair, path, value, rule):
    census_r, ref = pair
    d = census_r
    for k in path[:-1]:
        d = d[k]
    d[path[-1]] = value
    r = C.compare_reports(census_r, ref)
    assert not r["passed"] and r["first_difference"]["path"] == ".".join(path)
    assert r["first_difference"]["rule"] == rule


def test_rule6_key_sets_and_list_lengths(pair):
    census_r, ref = pair
    del census_r["probes"]["P4"]["metrics"]["lag1_p"]
    census_r["probes"]["P1"]["metrics"]["per_fold"].pop()
    r = C.compare_reports(census_r, ref)
    assert [d["rule"] for d in r["differences"]] == ["list length", "key set"]  # traversal order: P1 before P4
    assert r["first_difference"]["path"] == "probes.P1.metrics.per_fold"
    assert r["differences"][1]["v1"] == ["lag1_p"]
    census_r, ref = copy.deepcopy(ref), ref
    census_r["extra"] = 1
    assert C.compare_reports(census_r, ref)["first_difference"]["rule"] == "key set"


def test_rule6_failure_stops_the_census_and_logs_blocked(tmp_path, pins):
    def drift(ds, kind, est, scope, d):
        if ds == "ds004504" and kind == "classical" and est == "ts-lr":
            d["headline"]["score"] += 5e-6

    s = StandIn(edit=drift)
    with pytest.raises(C.ConsistencyFailure, match=r"headline\.score"):
        census(tmp_path, pins, s)
    out = tmp_path / "census"
    first = out / "units" / "ds004504" / "ts-lr"
    assert (first / C.REPORT).exists() and (first / "unit.json").exists() and not (first / "done.json").exists()
    blocked = (tmp_path / "BLOCKED.md").read_text()
    assert "Rule 6 classical consistency failure (ds004504/ts-lr)" in blocked
    assert "`headline.score`" in blocked and "No tolerance is widened" in blocked
    assert len(s.calls) == 1 and not (out / "census.lock").exists()


# --------------------------------------------------------------------------------------------- rule 7
def test_rule7_trigger_is_differs_from_both_classical_rows():
    s = {"D": {"ts-lr": "RED", "psd-lr": "RED", "fm:a@1": "GREEN", "fm:b@2": "RED"}}
    assert [c["estimator_id"] for c in C.surprising_cells(s)] == ["fm:a@1"]
    s = {"D": {"ts-lr": "RED", "psd-lr": "AMBER", "fm:a@1": "AMBER", "fm:b@2": "GREEN"}}
    assert [c["estimator_id"] for c in C.surprising_cells(s)] == ["fm:b@2"]
    assert C.surprising_cells({"D": {"ts-lr": "RED", "fm:a@1": "GREEN"}}) == []  # needs both classical rows


def _green_fm(ds, kind, est, scope, d):
    if ds == "ds004504" and kind == "fm" and scope == "auto":
        d["summary_state"] = "GREEN"


def test_rule7_logs_without_stopping_and_is_idempotent(tmp_path, pins):
    out, result = census(tmp_path, pins, StandIn(edit=_green_fm))
    cells = result["surprising_cells"]
    assert len(cells) == 5 and {c["dataset_id"] for c in cells} == {"ds004504"}
    blocked = (tmp_path / "BLOCKED.md").read_text()
    assert blocked.count("census Rule 7 surprising cell") == 5
    assert "all train/test disjoint: True" in blocked and "the census continued" in blocked
    assert "**Per-probe states:** P1 RED" in blocked and "npz `" in blocked
    C.rule7_sweep(out, json.loads((out / "plan.json").read_text()), tmp_path / "BLOCKED.md")
    assert (tmp_path / "BLOCKED.md").read_text() == blocked  # no duplicate entries on resume
    assert all(r["summary_state"] == "GREEN" for r in result["rows"]
               if r["dataset_id"] == "ds004504" and r["kind"] == "fm")  # the cell stays in every output


def test_rule7_nullcheck_bug_stops_the_census(tmp_path, pins):
    with pytest.raises(C.CensusStop, match="NullCheck bug"):
        census(tmp_path, pins, StandIn(edit=_green_fm, disjoint=False))
    blocked = (tmp_path / "BLOCKED.md").read_text()
    assert "NullCheck bug found" in blocked and "owner ticket" in blocked
    assert not (tmp_path / "census" / "census.json").exists()


# --------------------------------------------------------------------------------------------- aggregation
@pytest.fixture(scope="module")
def finished(tmp_path_factory, pins):
    tmp = tmp_path_factory.mktemp("census")
    out, result = census(tmp, pins, StandIn())
    return out, result


def test_census_json_rows_and_explicit_states(finished):
    out, c = finished
    assert c["schema"] == "nullcheck-census/1" and c["packet_sha256"] == C.SIGNED_PACKET_SHA256
    assert json.loads((out / "census.json").read_text()) == c
    assert len(c["rows"]) == 24 and len(c["pooled_identity_runs"]) == 12
    mire = [r for r in c["rows"] if r["estimator_id"].startswith("fm:mirepnet")]
    assert [r["status"] for r in mire] == ["SKIPPED (channel map)"] * 3
    assert [r["p7"]["state"] for r in mire] == ["GREEN", "GREEN", "RED"]
    assert all("template channels are not in the recording" in r["skip_reason"] for r in mire)
    for r in c["rows"]:
        if r["dataset_id"] == "ds004504" and r["status"] == "AUDITED":
            assert r["p5"]["state"] == "SKIPPED" and r["p5"]["reason"] == "no pre-cue windows (no cue onsets)"
    for r in c["rows"]:
        assert r["label"] in C.CLASSICAL or r["label"].startswith("braindecode/")  # repo names only
        if r["kind"] == "classical":
            assert r["p7"]["state"] == "N/A" and r["p7"]["reason"] == "no pretraining"
    assert [x["passed"] for x in c["consistency"]] == [True] * 6
    assert c["surprising_cells"] == []


def test_values_are_copied_from_unit_reports(finished):
    out, c = finished
    for r in c["rows"]:
        if r["status"] != "AUDITED":
            continue
        rep = json.loads((out / "units" / r["unit"] / C.REPORT).read_text())
        assert r["shortcut_tax_pp"]["value"] == rep["honest"]["gap_pp"]
        assert r["shortcut_tax_pp"]["ci"] == rep["honest"]["gap_ci_pp"]
        assert r["headline"]["score"] == rep["headline"]["score"]
        assert r["summary_state"] == rep["summary_state"]
        assert r["provenance"]["report_sha256"] == embeddings.sha256_file(out / "units" / r["unit"] / C.REPORT)


def test_esfr_columns_are_separate(finished):
    _, c = finished
    rows = {(r["dataset_id"], r["estimator_id"]): r for r in c["rows"]}
    fm = "fm:cbramod-pretrained@f97752d78686"
    da = rows[("ds004504", fm)]
    assert da["esfr"]["value"] is not None and da["esfr"]["identity_role"] == "same split as the task headline"
    assert da["esfr_pooled_diagnostic"]["value"] is None and "no pooled run" in da["esfr_pooled_diagnostic"]["reason"]
    db = rows[("BNCI2014_001", fm)]
    assert db["esfr"]["value"] is None and "not applicable to per-subject models" in db["esfr"]["reason"]
    assert db["esfr_pooled_diagnostic"]["identity_role"].startswith("pooled representation diagnostic")
    assert rows[("BNCI2014_001", "psd-lr")]["esfr"]["reason"].startswith("reference")


def test_hypotheses_values_only_fixed_cells(finished):
    _, c = finished
    h = c["hypotheses"]
    assert h["FH1"]["ds004504"]["reason"].startswith("not evaluable")
    assert [p["b"]["label"] for p in h["FH1"]["BNCI2014_001"]] == [
        "braindecode/cbramod-pretrained", "braindecode/eegpt-pretrained", "braindecode/signal-jepa"]
    assert {p["a"]["label"] for p in h["FH1"]["Lee2019_MI"]} == {"braindecode/signal-jepa"}
    assert sum(len(v) for v in h["FH2"].values()) == 30
    assert sum(len(v) for v in h["FH3"].values()) == 4
    assert all(len(v) == 3 for v in h["FH4"].values()) and len(h["FH4"]) == 5
    p = h["FH2"]["BNCI2014_001"][0]
    assert p["difference_of_point_estimates"] == p["a"]["value"] - p["b"]["value"]
    text = json.dumps(h).lower() + (finished[0] / "census.md").read_text().lower()
    for word in ("significan", "p-value", "excludes", "overlap"):
        assert word not in text


def test_markdown_and_svg_write_p7_next_to_every_fm_label(finished):
    out, c = finished
    md = (out / "census.md").read_text()
    svg = (out / "census.svg").read_text()
    for r in c["rows"]:
        label = f"`{r['label']}` ({C.p7_word(r)})"
        assert label in md
        assert f"{r['label']}  [{C.p7_word(r)}]" in svg
    assert md.count("SKIPPED (channel map): ") == 3
    assert "P7: RED (A1, R1)" in md and "P7: RED (A2, A3, R1)" in md
    assert "SKIPPED (no pre-cue windows (no cue onsets))" in md
    assert "Rule 6: classical consistency" in md and "values only" in md
    assert c["ai_disclosure"] in md


def test_aggregation_is_pure_and_deterministic(finished):
    out, _ = finished
    before = {n: (out / n).read_bytes() for n in ("census.json", "census.md", "census.svg")}
    C.aggregate(out)
    assert {n: (out / n).read_bytes() for n in before} == before


def test_aggregation_refuses_incomplete_units(finished, tmp_path):
    import shutil

    out = tmp_path / "copy"
    shutil.copytree(finished[0], out)
    (out / "units" / "lee2019_mi" / "pooled-p3_psd-lr" / "done.json").unlink()
    with pytest.raises(C.CensusStop, match="lee2019_mi/pooled-p3_psd-lr"):
        C.aggregate(out)


def test_script_wires_the_export_builder_and_default_hooks():
    script = REPO / "scripts" / "shortcut_census.py"
    tree = ast.parse(script.read_text())
    imports = {(n.module, a.name) for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert ("export_fm_container", "build") in imports
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "Hooks"]
    assert len(calls) == 1 and [k.arg for k in calls[0].keywords] == ["build"]  # verify/run_audit stay real
    r = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, check=True)
    assert "--data" in r.stdout and "--out" in r.stdout


def test_census_build_records_the_v1_manifest_path(monkeypatch):
    """Regression for the 2026-12-21 Rule 6 stop at bnci2014_001/ts-lr: provenance.manifest was the absolute path.
    A census MOABB container must record the same manifest path as the v1.0 reports, check the same file, and
    otherwise be built exactly as the export built it. The export default stays absolute, because the pinned
    export.json files were written with it. The builders are replaced by recorders, so no data is loaded."""
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import export_fm_container as X
    import shortcut_census as S

    calls = []
    for name in ("build_moabb", "build_bids"):
        monkeypatch.setattr(X, name, lambda *a, **k: calls.append((a, k)) or SimpleNamespace())
    monkeypatch.delenv("NULLCHECK_MANIFEST", raising=False)
    monkeypatch.chdir(REPO)
    for ds in C.DATASETS:
        cfg = REPO / C.CONFIGS / f"{STEM[ds]}.yaml"
        calls.clear()
        census_id, export_id = S.census_build(cfg)[1], X.build(cfg)[1]
        (ca, ck), (ea, ek) = calls
        assert census_id == export_id and ca == ea
        if "manifest" not in ek:  # BIDS (ds004504): nothing changes
            assert ck == ek
            continue
        v1_paths = {v1(STEM[ds], est)["provenance"]["manifest"] for est in C.CLASSICAL}
        assert v1_paths == {str(ck["manifest"])} == {"data/MANIFEST.sha256"}
        assert ck["manifest"].resolve() == ek["manifest"] == REPO / "data" / "MANIFEST.sha256"
        assert {**ck, "manifest": None} == {**ek, "manifest": None}


def test_fit_log_summary_reports_overlap_per_fold():
    import numpy as np

    from eeg_nullcheck.probes.engine import FitEvent

    log = harness.fit_log_summary([FitEvent("P2", "f0", np.array([0, 1, 2]), np.array([3, 4])),
                                   FitEvent("P2", "f1", np.array([0, 1, 3]), np.array([3, 4]))])
    assert [(e["n_fit"], e["n_predict"], e["disjoint"]) for e in log] == [(3, 2, True), (3, 2, False)]
    assert log[0]["predict_rows_sha256"] == log[1]["predict_rows_sha256"] != log[0]["fit_rows_sha256"]
