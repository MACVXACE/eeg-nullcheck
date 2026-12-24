# Tickets

| ID | Source | Change | Status |
|---|---|---|---|
| NC-01 … NC-09 | Day 0 | See SPEC appendix | Done (SPEC) |
| NC-10 | Owner patch 1 | `prepare_epoch`: demean → `resample_poly(padtype="line")` → notch | Done: `dsp.py`; test `test_demean_before_resample_removes_dc_transient` |
| NC-11 | Owner patch 2 | Permutation nulls reuse cached per-fold unsupervised features (built-in pipelines only; custom estimators are fully refit). P3 null compares `L_perm(ŝ)` with unpermuted `y_true` | Done: `probes/engine.py`, `probes/nulls.py`, `probes/p3_identity.py` (Gate-2 locked); test `test_engine_equivalence.py::test_cached_equals_plain` |
| NC-12 | Owner patch 3 | P4 verdict = worse of trial-position classifier and within-run lag-1 agreement | Done: `verdicts.p4`, `stats.lag1_agreement`, `probes/p4_time.py` (Gate-2 locked) |
| NC-13 | Owner patch 4 | P3/P6 RED needs ≥ headline − 5 pp **and** ≥ chance + 0.10; N/A when headline − chance ≤ 0.05; P6 eeg_high line exclusions | Done: `verdicts.py`; `test_verdicts.py` |
| NC-14 | Owner patch 5 | PSD uses fully covering Welch segments; 500 samples is identical to scipy (offsets 0/125/250); P5's 325 samples use offsets 0/75, so no sample is dropped | Done: `dsp.psd_cover`; tests |
| NC-15 | Owner patch 6 | D-C = Lee2019 subjects 1–10, pre-registered Day 1 (disk) | Done: `locked.yaml`, `configs/demo/lee2019_mi.yaml` |
| NC-16 | Found Day 2 | Resample-factor limit 50 → 1000. 50 would have rejected 512 Hz BioSemi data (needs 125/256) | Done: `locked.yaml`; test |
| NC-17 | Found Day 2 | MOABB `data_path()`/`get_data()` silently download missing files. Builders now run them with the network blocked, so a missing file raises MissingDataError | Done: `builders/_common.offline` |
| NC-18 | Found Day 2 | P5 validity uses the previous trial's full imagery period (cue + interval length), not just its task window. Stricter | Done: `builders/moabb.py` |
| NC-19 | Found Day 2 | `locked.yaml` moved into `src/eeg_nullcheck/core/` so pip users run the locked oracle and the deny rule on `core/**` covers it | Done |
| NC-20 | Found Day 2 | Invalid P5 windows are stored as NaN and the container enforces it, so substitute data can't be read silently | Done: `container.py` |
| NC-21 | Found Day 2 | Gate-1 timing records no accuracy, to protect pre-registration | Done: `scripts/gate1_timing.py` |
| NC-22 | Found Day 2 | Prior art: leakproof covers P1/P2; Wang et al. cover the identity-shortcut idea. Positioning narrowed | Done: `docs/PRIOR_ART.md`; owner reads `splittrace` + the ocular auditor |
| NC-23 | Found Day 2 | `scripts/download.py --subjects` applies to every listed dataset. Run BNCI and Lee separately | Documented (Day-2 commands) |
| NC-24 | Found Day 2 | ds004504 full container is ~2 GB float64 (estimate: ~26k segments × 19 ch × 500). Measured by gate1_timing | Done: measured (26888, 19, 500), 2.04 GB (`GATE_1_REVIEW.md` G1-04); D-A demo peak memory footprint 7061821176 B (psd-lr) / 7038080688 B (ts-lr) (`results/demo/ds004504_day8.log`, RUNLOG Day 8) |
| NC-25 | Gate-1 review, owner suggestion | Stateless per-epoch steps computed once before any split and cached; unsupervised fitted steps fitted per fold on training rows and reused across permutations; supervised tails refit every time (details: `GATE_1_REVIEW.md`) | Done: `probes/engine.py`; test `test_engine_equivalence.py::test_cached_equals_plain` |
| NC-26 | Gate-1 review | `n_jobs` for permutations, P3 identity folds and P4 nulls; per-permutation seeds from `core.stats.make_rng`, results identical for any `n_jobs` | Done: test `test_audit_real.py::test_full_audit_hygiene_and_determinism` (n_jobs 1 vs 2) |
| NC-27 | Gate-1 review | P3 returns N/A without fitting when `seen_fraction == 0` (S2) | Done: `test_sanity_gates.py::test_s2_lookup_na_under_honest_split` |
| NC-28 | Gate-1 review | `audit()` = `build_context()` + `compute_headline()` + probes; headline fitted only if P2/P3/P5/P6 are requested | Done: `probes/audit.py` |
| NC-29 | Gate-1 review | User `cv` semantics (splitter groups; fold lists taken as-is with overlap/range check) | Done: `probes/audit.py::_user_folds` |
| NC-30 | Gate-1 review | **SPEC amendment for owner:** `audit()` gains `n_jobs`, `cache_dir`, `record_fits` (additive; no effect on results) | Done: implemented (`probes/audit.py`); SPEC §2.1 amended by owner (2026-12-19) |
| NC-31 | Gate-1 review | Limitation: permutation-null fits run in worker processes and are not individually logged; they reuse the logged folds' index arrays | Done: documented (`GATE_1_REVIEW.md`) |
| NC-32 | Gate-1 review | P6 stores each family's null; P4 stores the lag-1 null | Done: `metrics.families.<name>.null`, `metrics.lag1_null` in every demo JSON |
| NC-33 | Gate-1 review | Probes built only on locked `core` functions; no new RNG call sites | Done: AST gate passes with no allowlist change |
| NC-34 | Gate-1 review G1-05 | Lee2019 source corrected: GigaDB via Wasabi S3, `nm000338` is metadata only | Done: SPEC §6 and appendix, `DATA_LICENSES.md`. Note: s02–s10 bytes were transferred from a NEMAR mirror (RUNLOG 2026-12-19); wording is the owner's call (`BLOCKED.md`) |
| NC-35 | Gate-1 review G1-07 | D-C contingency pre-registered | Done: SPEC §6; not triggered (all 10 subjects passed, RUNLOG Day 8) |
| NC-36 | Gate 3 (owner-approved Dec 17) | CLI `eeg-nullcheck report <json> --out DIR`: re-renders HTML + figures from an existing nullcheck-report.json; computes nothing. SPEC §2.5 gains this line (owner patch) | Done: `cli.py`; tests `test_cli_report_rerenders_existing_json` |
| NC-37 | Found Gate 3 | SPEC §2.1 shows `result.to_html(...)`, but `AuditResult` (`probes/result.py`) is Gate-2-locked and has no such method. The public call is `render_html(result, path)`. SPEC §2.1 owner patch | Done: `report/html.py`; SPEC §2.1 patched (`a56a520`) |
| NC-38 | Found Gate 3; owner-approved Dec 18 | SPEC §2.1 `AuditDataset.from_epochs` / `from_arrays` would need `container.py` (Gate-2-locked). Implemented as `builders/{epochs,arrays}.py` (SPEC §11 layout), exported as `eeg_nullcheck.from_epochs` / `from_arrays`. `pre_window` accepts only the locked P5 window or None. SPEC §2.1 owner patch | Done: tests `test_from_epochs_arrays.py` (bit-identical to `build_moabb` on BNCI s1), `test_window_indices.py`; SPEC §2.1 patched (`a56a520`) |
| NC-39 | Release audit Dec 19 (owner-approved in session) | SPEC §9 item 1: `eeg-nullcheck demo` writes runs to `reports/demo/<config>/<estimator>/`, copies each report JSON and `provenance.json` to `results/demo/`, and writes the index `results/provenance.json` (SHA-256 per file and config, run provenance). No new CLI flag. The index for the committed Day-8 runs was generated with the same function, recomputing nothing | Done: `cli.collect_demo`; tests `test_cli_unit.py::test_collect_demo_*`, `test_committed_demo_index_matches_committed_results` |
| NC-40 | Release audit Dec 19 (owner-approved in session) | SPEC §9 item 2: data-free CI workflow (AST gate, oracle lock, unit tests, ruff, mypy strict). `tests/realdata` stays on the data machine (fails hard without data) | Done: `.github/workflows/ci.yml`; not yet run on GitHub (no remote configured) |
| NC-V3-001 | Owner-approved Dec 24 (in session) | v3: evaluation-integrity library over finished evaluations, milestones M1–M5 (`docs/V3_ARCHITECTURE.md`); `[v2]` extra; version 3.0.0 | Open. M1 approved by the owner (2026-12-24). M2, M3 and M4 approved by the owner (2026-12-24). M5 in progress, Stage A only |
| Gate 3 | SPEC §12 | Owner sign-off of `docs/GATE_3_PACKET.md` (H1–H5, FM1–FM7, limitations) | Done: signed off by Varun Bajpai (2026-12-19) |
| Gate 4 | SPEC §12 | Owner sign-off of TKS demo rehearsal and release (`docs/TKS_DEMO.md`) | Done: signed off by Varun Bajpai (2026-12-19) |
