"""Sanity gates S1-S6 on real data (SPEC §7). S4 and S6 also live in Gate-1 tests
(test_p5_guard.py, test_container_real.py); they are re-asserted here so the Gate-2 packet lists all six."""

import numpy as np

import eeg_nullcheck.probes.audit as au
from eeg_nullcheck.core import splits
from eeg_nullcheck.core.verdicts import State
from eeg_nullcheck.probes import p1_split, p3_identity, p4_time

SEED = 20261216


def test_s1_naive_shares_subjects_in_every_fold_honest_in_none(ds004504_full):
    ctx, _ = au.build_context(ds004504_full)
    r = p1_split.run(ctx)
    assert r.verdict.state is State.RED
    assert r.metrics["folds_sharing_required_unit"] == r.metrics["n_folds"]
    honest_pairs = [(f.train, f.test) for f in ctx.honest_folds]
    ctx_h, _ = au.build_context(ds004504_full, cv=honest_pairs)
    assert p1_split.run(ctx_h).verdict.state is State.GREEN


def test_s2_lookup_na_under_honest_split(ds004504_full):
    honest = splits.honest_split(ds004504_full.meta, np.asarray(ds004504_full.y), "cross-subject", SEED)
    ctx, _ = au.build_context(ds004504_full, cv=[(f.train, f.test) for f in honest])
    r = p3_identity.run(ctx)
    assert r.verdict.state is State.NA and r.metrics["seen_fraction"] == 0.0


def test_s3_p4_skipped_static_label(ds004504_full):
    ctx, _ = au.build_context(ds004504_full)
    r = p4_time.run(ctx)
    assert r.verdict.state is State.SKIPPED and r.verdict.reason == "subject-level static label"


def test_s4_p5_index_guard(bnci_s1, lee_s1):
    for ds in (bnci_s1, lee_s1):
        m = ds.meta
        assert np.all(m["pre_stop_sample"] <= m["cue_sample"] - m["guard_samples"])


def test_s5_bnci_naive_headline_above_chance(bnci_all):
    ctx, _ = au.build_context(bnci_all)
    h = au.compute_headline(ctx)
    assert h["score"] > 0.5 and h["ci"][0] > 0.5


def test_s6_aux_channels(bnci_s1, lee_s1):
    assert list(bnci_s1.aux) == ["eog"] and list(lee_s1.aux) == ["emg"]
