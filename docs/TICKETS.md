# Tickets

| ID | Source | Change | Status |
|---|---|---|---|
| NC-01 … NC-09 | Day 0 | See SPEC appendix | Done (SPEC) |
| NC-10 | Owner patch 1 | `prepare_epoch`: demean → `resample_poly(padtype="line")` → notch | Done: `dsp.py`; test `test_demean_before_resample_removes_dc_transient` |
| NC-11 | Owner patch 2 | Permutation nulls reuse cached per-fold unsupervised features (built-in pipelines only; custom estimators are fully refit). P3 null compares `L_perm(ŝ)` with unpermuted `y_true` | Spec'd (SPEC §4.2, §4.1); implemented in Gate-2 probes |
| NC-12 | Owner patch 3 | P4 verdict = worse of trial-position classifier and within-run lag-1 agreement | Done: `verdicts.p4`, `stats.lag1_agreement`; probe in Gate 2 |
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
| NC-24 | Found Day 2 | ds004504 full container is ~2 GB float64 (estimate: ~26k segments × 19 ch × 500). Measured by gate1_timing | Open: check at Gate 1 |
| NC-36 | Gate 3 (owner-approved Dec 17) | CLI `eeg-nullcheck report <json> --out DIR`: re-renders HTML + figures from an existing nullcheck-report.json; computes nothing. SPEC §2.5 gains this line (owner patch) | Done: `cli.py`; tests `test_cli_report_rerenders_existing_json` |
| NC-37 | Found Gate 3 | SPEC §2.1 shows `result.to_html(...)`, but `AuditResult` (`probes/result.py`) is Gate-2-locked and has no such method. The public call is `render_html(result, path)`. SPEC §2.1 owner patch | Done: `report/html.py`; SPEC patch pending owner |
| NC-38 | Found Gate 3; owner-approved Dec 18 | SPEC §2.1 `AuditDataset.from_epochs` / `from_arrays` would need `container.py` (Gate-2-locked). Implemented as `builders/{epochs,arrays}.py` (SPEC §11 layout), exported as `eeg_nullcheck.from_epochs` / `from_arrays`. `pre_window` accepts only the locked P5 window or None. SPEC §2.1 owner patch | Done: tests `test_from_epochs_arrays.py` (bit-identical to `build_moabb` on BNCI s1), `test_window_indices.py`; SPEC patch pending owner |
