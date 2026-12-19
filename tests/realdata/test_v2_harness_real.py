"""v2 harness on real BNCI2014_001 subject 1 (docs/V2_FM_PLAN.md §4.7; owner Q8 regression).

run_audit must equal the locked audit() exactly: without a cache, with a cold cache, with a warm cache, and
when the warm cache is read under n_jobs=2. Corrupted cache entries (edited copies of a real entry) stop the run.
"""

import io
import json

import numpy as np
import pytest

import eeg_nullcheck.probes.audit as au
from eeg_nullcheck.errors import NullCacheCorrupt
from eeg_nullcheck.fm import harness as h


def _strip(d):
    if isinstance(d, dict):
        return {k: _strip(v) for k, v in d.items() if k not in ("created", "runtime_s", "n_jobs")}
    if isinstance(d, list):
        return [_strip(v) for v in d]
    return d


def _j(result):
    return json.dumps(_strip(result.to_dict()), sort_keys=True)


@pytest.fixture(scope="module")
def locked_json(bnci_s1):
    return _j(au.audit(bnci_s1, n_jobs=1))


def test_run_audit_without_cache_equals_locked_audit(bnci_s1, locked_json):
    buf = io.StringIO()
    result, prov = h.run_audit(bnci_s1, stream=buf)
    assert _j(result) == locked_json
    assert prov["p6_cache"] == [] and prov["dataset_sha256"] is None
    assert prov["perm_computed"]["P6/eeg_high"] == prov["perm_computed"]["P6/eog"] == 200
    out = buf.getvalue()
    assert "P6/eeg_high perm 200/200" in out and "P6/eog perm 200/200" in out and "P6 done:" in out


def test_cold_and_warm_cache_equal_locked_audit(bnci_s1, locked_json, tmp_path):
    cold, pc = h.run_audit(bnci_s1, p6_cache_dir=tmp_path, progress=False)
    warm, pw = h.run_audit(bnci_s1, p6_cache_dir=tmp_path, progress=False)
    par, pp = h.run_audit(bnci_s1, p6_cache_dir=tmp_path, progress=False, n_jobs=2)
    assert _j(cold) == locked_json
    assert _j(warm) == locked_json
    assert _j(par) == locked_json
    assert [e["status"] for e in pc["p6_cache"]] == ["miss", "miss"]
    assert [e["status"] for e in pw["p6_cache"]] == ["hit", "hit"] == [e["status"] for e in pp["p6_cache"]]
    assert [e["key"] for e in pc["p6_cache"]] == [e["key"] for e in pw["p6_cache"]]
    assert pc["perm_computed"]["P6/eog"] == 200 and pw["perm_computed"]["P6/eog"] == h.VERIFY_K
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(e["file"] for e in pc["p6_cache"])
    assert pc["dataset_sha256"] == pw["dataset_sha256"] == h.dataset_sha256(bnci_s1)


def test_corrupted_cache_entries_stop_the_run(bnci_s1, tmp_path):
    def run():
        return h.run_audit(bnci_s1, probes=["P6"], p6_cache_dir=tmp_path, progress=False)

    _, prov = run()
    path = tmp_path / prov["p6_cache"][0]["file"]
    with np.load(path, allow_pickle=False) as z:
        null, n_warn = np.array(z["null"]), int(z["n_warn"])
        pre, sha = str(z["key_json"]), str(z["null_sha256"])

    edited = null.copy()
    edited[150] += 0.25                     # value changed, stored checksum left as it was
    with path.open("wb") as fh:
        np.savez(fh, null=edited, n_warn=np.int64(n_warn), key_json=np.str_(pre), null_sha256=np.str_(sha))
    with pytest.raises(NullCacheCorrupt, match="checksum"):
        run()

    edited = null.copy()
    edited[0] += 0.25                       # consistent checksum, but permutation 0 no longer reproduces
    h.write_entry(path, edited, n_warn, pre)
    with pytest.raises(NullCacheCorrupt, match="recomputed"):
        run()

    h.write_entry(path, null, n_warn, pre.replace('"seed":20261216', '"seed":1'))
    with pytest.raises(NullCacheCorrupt, match="pre-image"):
        run()

    h.write_entry(path, null, n_warn, pre)  # the real entry restored: hit again
    _, again = run()
    assert [e["status"] for e in again["p6_cache"]] == ["hit", "hit"]
