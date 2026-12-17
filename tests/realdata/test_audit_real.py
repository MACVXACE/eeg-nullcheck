"""Full locked audit on real BNCI2014_001 subject 1: fit hygiene across every probe, and bit-identical
JSON across runs and n_jobs (CLAUDE.md §4, §5)."""

import json

import numpy as np

import eeg_nullcheck.probes.audit as au


def _strip(d):
    if isinstance(d, dict):
        return {k: _strip(v) for k, v in d.items() if k not in ("created", "runtime_s", "n_jobs")}
    if isinstance(d, list):
        return [_strip(v) for v in d]
    return d


def test_full_audit_hygiene_and_determinism(bnci_s1):
    ctx, dev = au.build_context(bnci_s1, record_fits=True)
    assert dev == []
    au.compute_headline(ctx)
    for fn in au.PROBES.values():
        fn(ctx)
    events = ctx.engine.fit_log
    assert {e.probe for e in events} >= {"headline", "P2", "P5", "P6/eeg_high", "P6/eog"}
    for e in events:
        assert np.intersect1d(e.fit_rows, e.predict_rows).size == 0, (e.probe, e.fold)
    a = _strip(au.audit(bnci_s1, n_jobs=1).to_dict())
    b = _strip(au.audit(bnci_s1, n_jobs=2).to_dict())
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert set(a["probes"]) == {"P1", "P2", "P3", "P4", "P5", "P6"}
    assert a["deviations"] == []
