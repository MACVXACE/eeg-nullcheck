# RUNLOG

## 2026-12-17 — Day 1 (owner machine, macOS, Python 3.15)

- `day1_verify.py names`: `eeg-nullcheck`, `bci-nullcheck` and `eegnullcheck` are FREE; `nullcheck` is TAKEN (v0.2.5, look-ahead leak finder). GitHub prior art: see `docs/PRIOR_ART.md`.
- `day1_verify.py ds004504`:
  - snapshot `ds004504:1.0.9`, 359 files, 5.78 GB total (raw ≈ 2.83 GB, derivatives ≈ 2.95 GB);
  - task `eyesclosed`; participants columns `participant_id, Gender, Age, Group, MMSE`; Group A=36, C=29, F=23;
  - sub-001 read by mne-bids: 500 Hz, 19 EEG, `line_freq=50.0`, 600 s, 0 annotations, no events.tsv (resting state).
- `day1_verify.py cues --subject 1`:
  - **BNCI2014_001:**
    - interval [2, 6]; 2 sessions × 6 runs; 250 Hz; 22 EEG + 3 EOG (EOG1–3);
    - `line_freq=50`. The 50 Hz PSD peak ratio is only 0.83–4.49, consistent with the online notch;
    - 48 cues/run, inter-cue 7.58–8.03 s, first cue at 3.00 s;
    - pre-window valid 48/48 in every run; guard check True.
  - **Lee2019_MI(test_run=True):**
    - runs `1train` + `4test` × 2 sessions; 1000 Hz; 62 EEG + 4 EMG;
    - `line_freq=60`, 60 Hz peak ratio 1.39–8.18;
    - 100 cues/run, inter-cue 10.58–13.18 s;
    - pre-window valid 100/100; guard check True.
  - MOABB paradigm keeps EEG only (confirmed). Negative `tmin` is accepted but unused.
- Downloads: BNCI subjects 1–9 complete (18 files, 0.78 GB, manifest written). Lee subjects 2–10 downloading (~1.14 GB/subject from NEMAR nm000338 v1.0.5).
- Licences: `docs/DATA_LICENSES.md`.

## 2026-12-17 — Day 2 build (sandbox: Python 3.13, moabb 1.7.2, mne 1.13.2, scipy 1.18.1, sklearn 1.9.1, pyriemann 0.12)

- Implemented:
  - `pyproject.toml`, `errors.py`, `config.py`, `dsp.py`, `container.py`, `pipelines.py`;
  - `builders/{_common,moabb,bids}.py`, `core/{splits,stats,verdicts}.py`, `core/locked.yaml`;
  - `configs/demo/*.yaml`;
  - scripts `lock_oracle.py`, `gate1_timing.py`, `gate1_packet.py`;
  - tests in `tests/unit` (46), `tests/realdata` (18), `test_oracle_lock.py`.
- Sandbox results:
  - `pytest tests/unit` 46 passed; `ruff` clean; `mypy --strict` clean (14 files);
  - `test_no_synthetic.py` fails with exactly the 3 proposed R2 entries in `core/stats.py`, as intended until the owner allowlists them;
  - real-data tests fail with `MissingDataError` (the sandbox has no network access to the data). This confirms the offline guard (NC-17): no silent download.
- Not run in the sandbox (needs the data machine): `tests/realdata`, `scripts/gate1_timing.py`, `scripts/gate1_packet.py`.

## 2026-12-17 — Gate-1 review follow-ups NC-34, NC-35 (docs only)

- **NC-34 (correction of the Day-1 entry above).** moabb 1.7.2 downloads Lee2019_MI from GigaDB on Wasabi S3
  (`moabb/datasets/Lee2019.py`: `Lee2019_URL = "https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100542/"`).
  `nemar_id = "nm000338"` is a metadata attribute only. The Day-1 line "from NEMAR nm000338 v1.0.5" is wrong.
  Fixed in `docs/DATA_LICENSES.md`; the SPEC §6 fix is an owner patch (SPEC is locked).
- **NC-35 (D-C contingency, pre-registered before any D-C demo run):** *If by Day 8 (Dec 24) fewer than 10 of
  Lee subjects 1–10 load and pass the manifest check, D-C runs on exactly those that do, listed in RUNLOG before
  the run. H5 stays exploratory and the report states the deviation.* The only Lee2019 result so far is the
  exploratory subject-1 audit in the Gate-2 packet, which is not the D-C demo.

## 2026-12-17 — Gate-2 blockers (branch `gate2-blockers`; owner Mac, macOS arm64, Python 3.15.2, 8 GB)

- **Blocker 1: n_jobs drift in `P6/eeg_high` null (test_audit_real).** Root cause is buffer alignment, not
  threading. Accelerate's lbfgs result depends on the input address. Parent-process fold features are
  page-aligned; joblib memmaps them at 16 bytes (`joblib.numpy_pickle.NUMPY_ARRAY_ALIGNMENT_BYTES = 16`).
  A misaligned copy *in the parent* reproduces the loky value for perm 81. Offsets 64/128 past a page
  boundary change it; offset 4096 does not.
  - Fix: `probes.engine.aligned()` gives every supervised fit (`_fit_predict_tail`, P3 `_identity_fold`)
    page-aligned (16384 B) inputs, copying only when needed. No backend change (loky kept): Python 3.15 here
    is a GIL build with `sys.flags.context_aware_warnings == 0`, so `warnings.catch_warnings` is not
    thread-safe and `prefer="threads"` would make ConvergenceWarning counts unreliable.
  - New real-data test `test_tail_fit_ignores_buffer_alignment` (perms 0 and 81 at offsets 16/48/128).
    Negative control: with `aligned` disabled it fails at (16, 81).
  - Also checked on full D-A (ds004504 A vs C, 26888 epochs): P6 eeg_high null for perms 0–3 is
    bit-identical between n_jobs=1 and n_jobs=4, so Accelerate's thread count (capped in loky workers) does
    not change results. Scratch diagnostic, not a result: no score from it is cited.
- **Blocker 2: memory on 8 GB.** `Engine._l1` caches only the final prefix output (covariances / PSD), not
  the band-passed signal. The swap came from transients of whole-array `EpochBandpass` / `LogPSD` calls.
  Measured on the 10-subject D-A subset: peak transient over the input size was 1.7x (ts-lr prefix),
  5.4x (psd-lr prefix) and 2.6x (P6 LogPSD).
  - Fix: L1 is computed in chunks of `L1_CHUNK = 2048` epochs, a multiple that keeps every epoch's offset
    mod 16384 unchanged. It is bit-identical to one whole-array call on the D-A subset and on BNCI 1–9 (new
    test `test_l1_chunked_equals_whole_array`, RAM, disk-write and disk-read paths). With `cache_dir` set,
    L1 is written straight to `.npy` and held as a read-only memmap.
- `scripts/gate2_packet.py`: the D-A projection times a batch of max(2, n_jobs) permutations under n_jobs
  and projects ceil(n_perm / batch) × batch wall time. The old formula divided an already-parallel time by
  n_jobs again. P6's own tail fit is timed (the old formula used the ts-lr tail). `n_perm` comes from
  `locked.yaml`, P3 identity runs ceil(k / n_jobs) rounds, and the default `--n-jobs` is
  min(4, cpu_count // 2).
- Checks: `pytest -q` 86 passed (0 failed, 0 skipped); `ruff check src tests scripts` clean;
  `mypy --strict src/` clean (28 files). `core/**`, the allowlist, the AST gate and `LOCK.sha256` are untouched.

## 2026-12-17 — Gate-2 packet regenerated at `fd9a2be`

- Command: `PATH=.venv/bin:$PATH caffeinate -i .venv/bin/python scripts/gate2_packet.py --n-jobs 4` (~67 min).
  Output: `docs/GATE_2_PACKET.md`, `results/gate2/*.json`, `results/gate2/realdata_junit.xml`.
- Checks: unit, real-data (31 testcases, 0 failed or skipped, `realdata_junit.xml`), AST gate, oracle lock,
  ruff, mypy strict: all PASS. S1–S6: all PASS.
- Locked audits at n_jobs=4 (`results/gate2/bnci2014_001_{ts-lr,psd-lr}.json`, `lee2019_mi_s1_ts-lr.json`):
  0 ConvergenceWarnings in every probe. The verdict states are those in the packet tables.
- D-A projection (`results/gate2/ds004504_projection.json`): `projected_total_min` 480.9 (ts-lr) and 447.4
  (psd-lr). P6 eeg_high permutation batch of 4 under 4 workers: 568.2 s / 529.3 s wall. Parent-process peak
  RSS 2.91 GB. The machine was swapping during the run (other apps included), so these are upper-end timings.
- loky printed its "A worker stopped while some jobs were given to the executor" UserWarning: its memory-leak
  guard recycles workers between tasks. Results are unaffected, because every task is self-contained and
  seeded by k (n_jobs parity is tested). It was not suppressed.

## 2026-12-17/18 — Day 6–7: report, figures, CLI (branch `gate3-report-cli`, on Gate-2 lock `ee17f3f`)

- Added:
  - `report/{html,json,figures}.py`: single-file HTML (inline CSS/SVG, no JS, ≤ 5 MB), schema-1.0 JSON
    read/validate, SVG + 300-dpi PNG figures;
  - `cli.py`: `run`, `demo` as SPEC §2.5, plus `report` (NC-36, owner-approved);
  - console script `eeg-nullcheck`; public exports `render_html`, `load_report`, `save_figures`, `write_json`.
  - No locked file touched. No new RNG call site, no new dependency (matplotlib was already pinned). No new
    CLI flags beyond SPEC §2.5.
- Determinism: every input is canonicalised through sorted-key JSON, the same form as `AuditResult.to_json`,
  so an in-memory result and its JSON file render byte-identical HTML. SVGs use a fixed hash salt and no
  date metadata.
- Tests:
  - `tests/unit/test_cli_unit.py` (7): parsing, demo plan from the real `configs/demo`;
  - `tests/realdata/test_report_real.py` (11): renders `results/gate2/bnci2014_001_{ts-lr,psd-lr}.json`;
    CLI `report`; CLI `run` on real BNCI2014_001 subject 1 (psd-lr); NC-E009 on an unverified dataset.
  - No D-A audit was run.
  - Not covered by real data until D-A runs: the P3 Identity-Lookup panel (bars, lookup null, subject
    confusion heatmap / top-k table). No real subject-level result exists yet.
- Checks: `pytest -q` 104 passed (0 failed, 0 skipped); `ruff check src tests scripts` clean;
  `mypy --strict src/` clean (33 files).
- Tickets NC-36–NC-38 in `docs/TICKETS.md`. SPEC §2.1 / §2.5 owner patch: NC-36, NC-37.

## 2026-12-18 — Day 7: `from_epochs` / `from_arrays` (NC-38, owner-approved), branch `gate3-report-cli`

- Added `builders/arrays.py` (`from_arrays`, shared `assemble` validation) and `builders/epochs.py`
  (`from_epochs`, `window_indices`). Both are exported from `eeg_nullcheck`. `container.py` stays locked
  and unchanged.
  - Each user epoch goes through the locked epoch-local `dsp.prepare_epoch`. No MNE filter/resample call
    (AST gate R5 passes).
  - `pre_window` accepts only the locked P5 window or None.
  - Unknown trial order stays -1, so P4 reports "trial order unknown".
  - Invalid pre-windows must be all-NaN (NC-20).
  - NC-E004/E007/E008 are raised where they apply.
- Real-data tests (`tests/realdata/test_from_epochs_arrays.py`, 22):
  - `mne.Epochs` cut from the real BNCI2014_001 s1 MOABB raws (cue-anchored, no baseline, no filter), and
    NumPy arrays sliced from them. Both reproduce `build_moabb`'s container bit-for-bit (EEG, EOG, P5
    windows, labels, metadata). P1/P4 audit results are identical.
  - 16 error paths, on real arrays with a field removed or altered.
  - Unit: `test_window_indices.py` (4), integer window arithmetic only.
- Checks: `pytest -q` 130 passed (0 failed, 0 skipped); ruff clean; `mypy --strict src/` clean (35 files).
- SPEC §2.1 owner patch for NC-38: `scratchpad/SPEC_NC38.patch`. It applies before or after the NC-36/37
  patch.

## 2026-12-18 — Day 7: examples (`examples/from_epochs.py`, `examples/from_arrays.py`), branch `gate3-report-cli`

- Added two examples on real BNCI2014_001 subject 1, loaded offline through `call_offline`. No synthetic data;
  the AST gate scans `examples/` and passes.
  - `from_epochs.py`: cue-locked `mne.Epochs` (tmin -1.5, tmax 2.5, no baseline, no filter) -> `from_epochs`.
  - `from_arrays.py`: task window, P5 window and EOG cut by sample index from the unfiltered raws ->
    `from_arrays`.
  - Both take `--subject`, `--probes` and `--out`, then write `nullcheck-report.json` and
    `nullcheck-report.html`.
- Checks: `pytest -q` 134 passed (0 failed, 0 skipped); ruff clean (src, tests, scripts, examples); `mypy --strict src/` clean (35 files).
- Tests (`tests/realdata/test_examples.py`, 4):
  - each example's loader gives a container bit-identical to `build_moabb` on BNCI s1;
  - each script runs end to end with `--probes P1 P4`, and its JSON passes `report.json.validate`.
- Smoke runs:
  - commands: `python examples/{from_epochs,from_arrays}.py --probes P1 P4 --out <scratchpad>/ex_<name>`.
  - Both print `RED` (summary_state in `<scratchpad>/ex_<name>/nullcheck-report.json`).
  - The RED comes from P1: "2 session(s) appear in both train and test" under the auto cross-session claim.
    It is structural, with no fit, and matches the P1 RED in `results/gate2/bnci2014_001_ts-lr.json`
    ("18 session(s) ..."). P4 is GREEN ("trial position: 0.500 (p=0.4925)").
  - The P1/P4 outputs of the two examples are identical (runtime excluded).

## 2026-12-18 — Day 8 D-A: ds004504 (A vs C), locked demo audit, both estimators (commit `6e0757c`)

- Run at clean `a67bcec` (`provenance.json` `git_sha` has no "(uncommitted changes)"), single job (CLI default
  `n_jobs=1`), arguments exactly as `configs/demo/ds004504.yaml`:
  `/usr/bin/time -l .venv/bin/eeg-nullcheck run --bids ~/data/ds004504 --task eyesclosed --label participants.tsv:Group --classes A,C --segment 2.0 --estimator {psd-lr,ts-lr} --out reports/demo/ds004504/<est>`.
  Log: `results/demo/ds004504_day8.log`. Copies and hashes: `results/demo/ds004504/<est>/`, `results/demo/SHA256SUMS`.
- Wall time and memory (`/usr/bin/time -l`, `results/demo/ds004504_day8.log`): psd-lr 13937.58 s real, max RSS
  3300687872 B, peak footprint 7061821176 B; ts-lr 23773.64 s real, max RSS 2704146432 B, peak footprint 7038080688 B.
- Dataset (`dataset` block): 65 subjects, 26888 epochs (A 14684, C 12204), 19 EEG, label scope subject, claim
  cross-subject, user split "Naive shuffled 5-fold (common practice)". 0 ConvergenceWarnings in every probe.
- `results/demo/ds004504/psd-lr/nullcheck-report.json`: `summary_state` RED.
  - headline (naive) 0.833 [0.801, 0.863]; honest cross-subject 5-fold 0.711 [0.658, 0.762]; gap 12.2 pp [9.6, 14.8].
  - P1 RED (65 subjects in both train and test); P2 RED (gap 12.2 pp); P3 RED (identity lookup 0.934 vs
    headline 0.833, p=0.0010; subject-ID 0.832 vs chance 0.015; `seen_fraction` 1.0); P4 SKIPPED (subject-level
    static label); P5 SKIPPED (no cue onsets); P6 GREEN (eeg_high alone 0.692, p=0.2537).
- `results/demo/ds004504/ts-lr/nullcheck-report.json`: `summary_state` RED.
  - headline (naive) 0.901 [0.880, 0.919]; honest 0.727 [0.660, 0.789]; gap 17.4 pp [12.4, 22.7].
  - P1 RED; P2 RED (gap 17.4 pp); P3 RED (identity lookup 0.995 vs headline 0.901, p=0.0010; subject-ID 0.990
    vs chance 0.015; `seen_fraction` 1.0); P4 SKIPPED; P5 SKIPPED; P6 GREEN (eeg_high alone 0.692, p=0.2537).
- The P6 eeg_high score/p are identical across estimators by construction: P6 fits its own fixed
  LogPSD+StandardScaler+LR per family (`probes/p6_nonneural.py`), independent of `--estimator`, with the same seed.
- RED on D-A is the pre-registered expectation (`configs/demo/ds004504.yaml`: "Expected RED case").

## 2026-12-19 — Lee2019_MI subjects 2–10 added to `data/MANIFEST.sha256` (D-C prep, NC-35 not triggered)

- Source: the 18 `.mat` files for s02–s10 (sessions 1, 2) were obtained into
  `~/mne_data/NEMAR/nm000338/sourcedata/session{1,2}/s{N}/`, not via `scripts/download.py`. That mirror's
  `sourcedata_provenance.json` states it was staged with `moabb.datasets.Lee2019_MI.data_path()` (moabb 1.5.0) from the
  GigaDB path `.../gigadb-datasets/live/pub/10.5524/100001_101000/100542`, upstream filenames restored.
- Checks:
  - all 20 files (s01–s10 × 2 sessions) match the mirror's recorded SHA-256 and byte size (20/20); all have a
    `MATLAB 5.0 MAT-file` header and `scipy.io.whosmat` lists `EEG_MI_train`, `EEG_MI_test` (1×1 struct) in each.
  - Independent anchor to our own GigaDB downloads: s01 (both sessions, already in the manifest) and
    `session1/s2/sess01_subj02_EEG_MI.mat` (an earlier direct GigaDB download) are byte-identical to the mirror copies.
- Placement: MOABB's `data_path()` (used by `build_moabb`) only reads
  `~/mne_data/MNE-lee2019-mi-data/gigadb-datasets/...`. The 17 missing files were hard-linked there from the mirror
  (no extra disk). An incomplete aria2 download `session2/s2/sess02_subj02_EEG_MI.mat` (584190507 B, with its
  `.aria2` control file) was moved to `~/mne_data/_lee2019_partial_aria2/`, not deleted.
- Manifest: 18 lines added in the existing `<sha256>  <bytes>  <path relative to ~/mne_data>` format, sorted as
  `scripts/download.py` sorts them (38 lines total).
- Verification:
  - `awk '{print $1"  "$3}' data/MANIFEST.sha256 | (cd ~/mne_data && shasum -a 256 -c -)`: 38 OK (the size
    column has to be dropped, because `shasum -c` does not read the 3-column format directly). Sizes: 38/38 match.
  - `Lee2019_MI.data_path(s)` under `call_offline` + `verify_files` for s1–s10: 20 files OK, no download attempted.
- NC-35: all 10 pre-registered subjects pass the manifest check, so D-C runs on subjects 1–10 with no contingency
  subset. Whether every subject also *loads* is established by the D-C run itself.
- Note for the owner: `docs/DATA_LICENSES.md` (D-C row) and SPEC §6 / NC-34 say "no file comes from NEMAR". The
  s02–s10 bytes were transferred from the NEMAR nm000338 mirror. Their content is the GigaDB upload (above), but that
  wording is now inaccurate about the transfer route. Not edited here (SPEC is locked; the docs wording is the owner's call).
- Checks before commit: `pytest -q` 134 passed (0 failed, 0 skipped, 557.74 s); `ruff check src tests scripts examples`
  clean; `mypy --strict src/` clean (35 files).
- Next: overnight D-B (`BNCI2014_001` s1–9) + D-C (`Lee2019_MI` s1–10), both estimators, via `/tmp/day8_db_dc.sh`
  (outside the repo), same arguments as `eeg-nullcheck demo`, log `results/demo/day8_db_dc.log`.

## 2026-12-18 — Day 8 D-B (`BNCI2014_001` s1–9) and D-C (`Lee2019_MI` s1–10), locked demo audits, both estimators (commit `882b3db`; logged 2026-12-19 on branch `release-v1.0.0`)

- Run at clean `5d8aa76` (`provenance.json` `git_sha` = `5d8aa7686db17f7ef7fb70c9059b2ffc74b0473a`, no "(uncommitted
  changes)"), single job (CLI default `n_jobs=1`), arguments exactly as `configs/demo/{bnci2014_001,lee2019_mi}.yaml`:
  `/usr/bin/time -l .venv/bin/eeg-nullcheck run --moabb {BNCI2014_001,Lee2019_MI} --subjects <1–9 | 1–10>
  --classes left_hand,right_hand --estimator {ts-lr,psd-lr} --out reports/demo/<dataset>/<est>` (driver script
  `/tmp/day8_db_dc.sh`, outside the repo). Log: `results/demo/day8_db_dc.log` (start/end lines, exit 0).
  Copies and hashes: `results/demo/<dataset>/<est>/`, `results/demo/SHA256SUMS` (10/10 OK on 2026-12-19 with
  `shasum -a 256 -c results/demo/SHA256SUMS`; `reports/demo/...` and `results/demo/...` copies are byte-identical).
- NC-35: all 10 pre-registered Lee subjects loaded and passed the manifest check. No contingency subset.
- Wall time and memory (`/usr/bin/time -l`, `results/demo/day8_db_dc.log`):

  | Run | real (s) | max RSS (B) | peak memory footprint (B) |
  |---|---|---|---|
  | bnci2014_001/ts-lr | 440.75 | 1800765440 | 1974044688 |
  | bnci2014_001/psd-lr | 531.09 | 2032975872 | 2152253528 |
  | lee2019_mi/ts-lr | 2438.49 | 3472850944 | 17956386184 |
  | lee2019_mi/psd-lr | 1182.31 | 4519313408 | 18097812968 |

- Warnings: 0 ConvergenceWarnings in the headline and in every probe of all four runs (`headline.n_convergence_warnings`,
  `probes.*.n_convergence_warnings`). The log holds 400 moabb `FutureWarning` lines (montage name
  `standard_1005` deprecated in MNE 1.14); counted, not suppressed.
- Dataset blocks (`dataset`, `scopes`, `user_split`):
  - D-B: 9 subjects, 2592 epochs (left_hand 1296, right_hand 1296), 22 EEG, EOG1–3, line_freq 50.0,
    `pre_valid_fraction` 1.0; label scope trial, claim cross-session, fit scope per-subject; user split
    "Naive shuffled 5-fold (common practice)".
  - D-C: 10 subjects, 4000 epochs (left_hand 2000, right_hand 2000), 62 EEG, EMG1–4, line_freq 60.0,
    `pre_valid_fraction` 1.0; same scopes and user split.
- `results/demo/bnci2014_001/ts-lr/nullcheck-report.json`: `summary_state` RED; `not_scored` [P3].
  - headline (naive) 0.691 [0.576, 0.938]; honest cross-session (9 folds) 0.694 [0.549, 0.917]; gap −0.3 pp
    [−1.7, 6.9].
  - P1 RED (18 sessions shared; 45/45 folds share a session); P2 GREEN (gap −0.3 pp, CI low −1.7 pp); P3 N/A (labels
    vary within subject); P4 GREEN (trial position 0.528, p=0.0649; lag-1 0.440 vs expected 0.478, p=1.0000);
    P5 GREEN (pre-cue EEG 0.486, p=0.7114, 2592 valid); P6 AMBER (eog 0.528, p=0.0050, AMBER; eeg_high 0.472,
    p=0.9801, GREEN).
- `results/demo/bnci2014_001/psd-lr/nullcheck-report.json`: `summary_state` RED; `not_scored` [P3].
  - headline 0.590 [0.542, 0.781]; honest 0.556 [0.500, 0.819]; gap 3.5 pp [−3.8, 8.7].
  - P1 RED (18 sessions); P2 GREEN (gap 3.5 pp, CI low −3.8 pp); P3 N/A; P4 GREEN (0.528, p=0.0649); P5 GREEN
    (0.497, p=0.4627); P6 AMBER (eog 0.528, p=0.0050; eeg_high 0.472, p=0.9801).
- `results/demo/lee2019_mi/ts-lr/nullcheck-report.json`: `summary_state` RED; `not_scored` [P3].
  - headline 0.704 [0.661, 0.779]; honest cross-session (10 folds) 0.640 [0.565, 0.720]; gap 6.4 pp [0.1, 13.5].
  - P1 RED (20 sessions; 50/50 folds); P2 AMBER (gap 6.4 pp, CI low 0.1 pp > 0); P3 N/A; P4 AMBER (trial position
    0.570, p=0.0010; lag-1 0.442 vs expected 0.495, p=1.0000); P5 GREEN (0.502, p=0.2338, 4000 valid); P6 AMBER
    (emg 0.531, p=0.0050; eeg_high 0.524, p=0.00995, both AMBER; eeg_high excludes 58–62 Hz only, since
    2·60 Hz ≥ 112.5 Hz).
- `results/demo/lee2019_mi/psd-lr/nullcheck-report.json`: `summary_state` RED; `not_scored` [P3, P5].
  - headline 0.633 [0.623, 0.685]; honest 0.623 [0.575, 0.667]; gap 1.0 pp [−2.6, 5.8].
  - P1 RED (20 sessions); P2 GREEN (gap 1.0 pp, CI low −2.6 pp); P3 N/A; P4 AMBER (0.570, p=0.0010); **P5 SKIPPED**
    ("estimator raised ValueError on pre-cue windows: non-positive PSD value; refusing to clip (SPEC §3.5)"; no P5
    metrics); P6 AMBER (emg 0.531, p=0.0050; eeg_high 0.524, p=0.00995).
- Estimator-independent probes match across estimators by construction (same seed, no use of `--estimator`): P1, P4
  and P6 are identical between ts-lr and psd-lr on each dataset (the same holds for P6 on D-A, above).
- Hypotheses touched (full table in `docs/GATE_3_PACKET.md`): H3 (D-B ts-lr: P4 GREEN and P5 GREEN) holds.
  H4 (exploratory): P6 AMBER on D-B (EOG) and D-C (EMG and eeg_high). H5 (exploratory): D-C naive vs cross-session
  gap 6.4 pp (ts-lr, AMBER) and 1.0 pp (psd-lr, GREEN).
- D-B summary RED comes from P1 alone (structural: naive split vs auto cross-session claim, no fit), as already seen
  in `docs/GATE_2_PACKET.md`. The `lee2019_mi/psd-lr` P5 skip has not been diagnosed (`BLOCKED.md`, open item 1).

## 2026-12-19 — v1.0.0 release candidate, branch `release-v1.0.0` (stops before merge/tag; owner sign-off pending)

- Owner override of the Gate-3 stop (CLAUDE.md §8.6), chosen in-session: `BLOCKED.md`. No locked or owner-maintained
  file touched (`git diff --name-only 882b3db..HEAD`).
- SPEC §9 audit gaps and fixes:
  - item 1: `eeg-nullcheck demo` wrote no `results/provenance.json` and wrote to `reports/<config>/`. Now it writes runs to
    `reports/demo/<config>/<est>/`, copies each JSON and `provenance.json` to `results/demo/`, and writes the index
    `results/provenance.json` (`cli.collect_demo`, NC-39). The index for the committed Day-8 runs was generated with
    the same function, recomputing nothing: `python -c "from eeg_nullcheck.cli import *; collect_demo(demo_plan(DEMO_CONFIGS,
    DEMO_OUT), DEMO_CONFIGS, DEMO_RESULTS, DEMO_INDEX)"`. The 12 `results/demo/` copies were rewritten byte-identical
    (no git change), and every SHA-256 in the index matches `results/demo/SHA256SUMS` where listed. The index
    also covers the 2 D-A `provenance.json` files that SHA256SUMS does not list. `results/demo/SHA256SUMS` is left as
    the Day-8 record.
  - item 2: there was no CI workflow. Added `.github/workflows/ci.yml` (data-free: AST gate, oracle lock, unit tests,
    ruff, mypy strict; NC-40). Not yet run on GitHub: no remote is configured.
  - items 4–6: `README.md`, `docs/TECHNICAL_NOTE.md`, `docs/TKS_DEMO.md`, plus `docs/LIMITATIONS.md` (SPEC §8).
    Non-claims (SPEC §1) and the AI disclosure (CLAUDE.md §10) were checked verbatim by script in README and the
    technical note.
  - item 7: completed tickets closed in `docs/TICKETS.md` with evidence. Still open: NC-30 (SPEC §2.1 amendment),
    Gate 3 and Gate 4 sign-off.
- Version 1.0.0 in `pyproject.toml` and `eeg_nullcheck.__version__`. `__version__` feeds `oracle.version` in reports and
  the engine cache key (`probes/engine.py`, cache only). The committed demo JSONs keep `oracle.version` 0.1.0.dev0;
  the oracle is unchanged (`eval/LOCK.sha256`).
- TKS demo commands verified: `eeg-nullcheck report results/demo/ds004504/ts-lr/nullcheck-report.json --out <dir>`
  (5.045 s total, 14 files written; HTML differs from the committed one only in the provenance footer) and the two
  `jq` one-liners in `docs/TKS_DEMO.md` (outputs pasted there verbatim).
- No new number was computed in this session. Every number in the new docs is copied from
  `results/demo/*/*/nullcheck-report.json` or the two Day-8 logs, generated by a read-only script over those files.
- Checks (final code state, version 1.0.0):
  - `.venv/bin/pytest -q`: 137 passed (0 failed, 0 skipped), 292 warnings, 497.13 s. Before the change: 134 passed,
    292 warnings, 507.42 s at `882b3db`. After `cli.py`: 137 passed, 541.92 s.
  - `.venv/bin/ruff check src tests scripts examples`: clean.
  - `.venv/bin/mypy --strict src/`: clean (35 files).
  - `.venv/bin/pip install -e .`: `Successfully installed eeg-nullcheck-1.0.0`; `pip wheel --no-deps .` builds
    `eeg_nullcheck-1.0.0-py3-none-any.whl`, including `core/locked.yaml`.
- Warning to note: sklearn 1.10 `FutureWarning` that `LogisticRegression(C=...)` is removed in 1.14 (the locked
  default estimators use `C=1.0`). Pinned at scikit-learn 1.10.0 in `requirements.lock.txt`.
- Packet: `docs/GATE_3_PACKET.md`.

## 2026-12-19 — NC-V2-001 Stop Gate 2: design and live card verification (branch `v2-fm-shortcut-tax`)

- Change: `docs/V2_FM_PLAN.md` (design only). No `src/`, `scripts/`, test, config or locked file written
  (`eval/LOCK.sha256` untouched). No torch/braindecode in `.venv` (checked with `importlib.util.find_spec`: both None).
- Network (CLAUDE.md §9, NC-V2-001 allowlist only), read-only HTTPS GET with `curl -sS -f`, at 2026-12-19T08:00:59Z:
  `https://huggingface.co/api/models?author=braindecode&limit=200` (148 repos);
  `https://huggingface.co/api/models/braindecode/<repo>` and `https://huggingface.co/braindecode/<repo>/raw/main/README.md`
  for 21 repos. The commit SHA of each of the 10 cards in the plan's Table 1 was read again after the fetch: all unchanged.
  Snapshots stay in the session scratchpad (not committed; plan Q2). Commit SHAs and README SHA-256s: plan Table 1.
- No metric was computed. Numbers quoted in the plan come from `results/demo/*/*/nullcheck-report.json`
  (`probes.*.runtime_s`, `dataset.n_epochs`) and `results/demo/{ds004504_day8,day8_db_dc}.log` (peak memory footprint),
  read by script; `hw.memsize` = 8589934592. RAM/hashing figures for v2 are labelled arithmetic estimates.
- Checks (code unchanged since `d2ee2b2`): `.venv/bin/pytest -q`: 137 passed (0 failed, 0 skipped), 292 warnings,
  497.25 s. `.venv/bin/ruff check src tests scripts examples`: clean. `.venv/bin/mypy --strict src/`: clean.
- Stop: awaiting owner approval of `docs/V2_FM_PLAN.md` and decisions Q1–Q12 before any implementation.

## 2026-12-19 — NC-V2-001: commit HF card snapshots as fixtures (owner-approved in session, plan Q2)

- Added `tests/fixtures/hf_cards/<repo>@<sha12>/{README.md,api.json}` for the 10 cards in `docs/V2_FM_PLAN.md`
  Table 1. These are byte-exact copies of the 2026-12-19T08:00:59Z fetch (no new network access), plus
  `tests/fixtures/hf_cards/SHA256SUMS` (`shasum -a 256`, 20 files).
- Checks by script: each README SHA-256 appears in plan Table 1 (10/10); each folder's `<sha12>` equals `api.json`
  `sha` (10/10); `shasum -a 256 -c SHA256SUMS`: 20 OK, 0 failed. Total size 116 KB.
- Not committed (still only in the session scratchpad): the other 11 fetched repos (`SignalJEPA-pretrained`,
  `signal-jepa_without-chans`, `Labram-Braindecode`, `biot-pretrained-prest-16chs`, `biot-pretrained-shhs-prest-18chs`,
  `codebrain-pretrained`, `eegdino-small-pretrained`, `EEGX`, `samba-2s-pretrained`, `Labram`, `REVE`).
- Checks: `.venv/bin/pytest -q`: 137 passed (0 failed, 0 skipped), 292 warnings, 502.23 s. ruff clean. mypy --strict
  clean. No code, locked file or metric changed.
- Stop: awaiting owner review of Q1–Q12.

## 2026-12-19 — NC-V2-001: owner sign-off Q1–Q12; remaining verdict-table card fixtures

- Owner decisions Q1–Q12 recorded in `docs/V2_FM_PLAN.md` §10.
- Added fixtures (byte-exact copies of the 2026-12-19T08:00:59Z fetch; no new network access):
  `EEGX@c5920117ed3b`, `samba-2s-pretrained@8bec15ce19c3`, `Labram@014817361085` and `REVE@8d9dc98c5a90` (the 4 remaining
  cards in the plan's §2.5 verdict table), plus `biot-pretrained-shhs-prest-18chs@499cd87f693b`, the `base_model` parent
  of `biot-pretrained-six-datasets-18chs`, which P7 must resolve offline. `tests/fixtures/hf_cards/SHA256SUMS` was
  regenerated: 15 cards, 30 files, `shasum -a 256 -c`: 30 OK.

## 2026-12-19 — NC-V2-001 Step 1: Module A, P7 pretraining-contamination auditor

- New: `src/eeg_nullcheck/fm/{__init__.py,contamination.py,aliases.yaml}`, `tests/unit/test_p7_cards.py`. Appended
  `NC-E013 CardNotAllowlisted`, `NC-E014 CardRevisionMismatch`, `NC-E015 CardFormatChanged`,
  `NC-E016 EmbeddingProvenanceError` (used in Module B) and `NC-E017 NullCacheCorrupt` to `errors.py` (not locked).
  No locked file touched. No new dependency (stdlib `urllib`, pinned pyyaml).
- P7 runs fully offline on `tests/fixtures/hf_cards/`. It reproduces the 42-check matrix pre-registered in
  `docs/V2_FM_PLAN.md` §2.5 (14 cards × D-A/D-B/D-C) with no change to the plan: RED = signal-jepa and
  mirepnet on Lee2019_MI, STEEGFormer-base on BNCI2014_001; GREEN = eegpt, cbramod, bendr on all three, plus
  signal-jepa and mirepnet on D-A/D-B; N/A = Labram, REVE (no weights); AMBER otherwise.
- The alias map holds only the evidence-backed ids (owner Q3). `on004504` follows NEMAR's documented
  `on` = OpenNeuro-copy convention quoted in the card preamble; no card lists it. EEGPT's downstream prose mention of
  `BCIC-IV-2a` is not an alias. The test `test_outside_mentions_are_information_only` exercises outside-section
  detection with it as an unmapped target (GREEN, lines 29/30/37).
- No network access in this step (offline fixtures; the SHA-sandwich test serves committed snapshot bytes).

## 2026-12-19 — NC-V2-001 Step 2: P6 null cache + live per-permutation progress (v2 harness)

- New: `src/eeg_nullcheck/fm/harness.py` (`run_audit`, `CachingEngine`, `Progress`, key/hash helpers),
  `scripts/bench_p6_cache.py`, `tests/unit/test_v2_harness.py` (data-free: key sensitivity, oracle file set == the
  20 `eval/LOCK.sha256` entries and hashes, progress throttling), `tests/realdata/test_v2_harness_real.py` (BNCI s1).
  The owner named `tests/unit/test_v2_harness.py`. The bit-identity regression needs real data, so it lives in
  `tests/realdata/` per CLAUDE.md §1, under a distinct basename to avoid a pytest module-name clash.
- Hook: `CachingEngine(Engine)` overrides only `permutation_null` and calls the locked `engine._perm_one` (owner
  Q8) through `joblib.Parallel(return_as="generator")` for per-permutation stderr progress. `run_audit` repeats the
  locked `audit()` steps with that engine swapped into the context. No locked file edited or monkeypatched.
- Cache key (owner Q9): `dataset_sha256`, `split_hash`, `seed`, `n_perm`, `family`, `oracle` (SHA-256 over the 20
  locked files' hashes, computed inside the installed package) and versions (eeg_nullcheck, numpy, scipy, scikit-learn).
  Each hit checks the stored pre-image and the null checksum and recomputes permutations 0–1 bit-exactly; otherwise
  `NullCacheCorrupt` (NC-E017).
- Regression (`tests/realdata/test_v2_harness_real.py`, 3 tests): `run_audit` equals locked `audit()` (JSON, timestamp
  and runtime stripped) with no cache, cold cache, warm cache, and warm cache read with `n_jobs=2`. Edited copies of a
  real cache entry (checksum broken; permutation 0 changed with a valid checksum; pre-image seed changed) each raise
  `NullCacheCorrupt`. Standalone run: 9 passed in 191.33 s (with the unit file).
- Q10 (hard `n_jobs=1` below 16 GiB) is enforced in the census (Module C), not in `run_audit`. The locked n_jobs
  parity tests run `n_jobs=2` on this 8 GB machine.

## 2026-12-19 — NC-V2-001 Step 2: P6 cache benchmark on D-B (BNCI2014_001, subjects 1–9)

- Command: `/usr/bin/time -l .venv/bin/python scripts/bench_p6_cache.py > results/v2/p6_cache_bench.log 2>&1` at
  `53a687c` (`git_dirty` false). Locked defaults: ts-lr, locked seed and n_perm, `n_jobs=1`. Cold run into a fresh temp
  cache, then a warm run reading it. Output: `results/v2/p6_cache_bench.json` (and `.log`, including live progress).
- Every number below is from `results/v2/p6_cache_bench.json`, read by script:
  - `n_epochs` 2592; `dataset_sha256` `1bfcbf64bc5352b43cde75cd7e1ec30a0c551bde2efe5f239b8b540fda878ee1`.
  - P6 `runtime_s`: cold 246.14, warm 4.45 (`p6_speedup` 55.31). Audit wall: cold 412.6 s, warm 172.4 s
    (`wall_speedup` 2.39). The remaining warm time is P4 (89.8 s) and P5 (63.3 s), which are estimator- or
    label-dependent and not cached.
  - `perm_computed`: cold P6/eog 200 and P6/eeg_high 200; warm 2 each (hit verification), P5 200 in both runs.
  - Cache events: cold miss/miss, warm hit/hit. `cold_warm_reports_identical`: true.
  - `peak_rss_bytes` 1632845824; `/usr/bin/time -l` peak memory footprint 1971095568 B, 611.19 s real (includes
    the 21.9 s build).
- No accuracy or score was printed or stored by the script. The verdict states appear only in the progress log.
- D-A was not benchmarked (cold P6 alone is 13526.8–23421.0 s in the v1 demo JSONs).

## 2026-12-19 — NC-V2-001: remove derived alias `on004504` (owner review of Steps 1–2)

- The owner asked to remove the derived alias "`nm004504`". The alias map holds no such id; the only derived alias was
  `on004504` (NEMAR `on` convention), so that one was removed from `src/eeg_nullcheck/fm/aliases.yaml`.
  `ds004504` now matches only `ds004504`. `docs/V2_FM_PLAN.md` §2.3 updated. `test_alias_map_has_no_speculative_aliases`
  pins it. The 42-check P7 matrix is unchanged (no fetched card lists either id).
- Owner approvals recorded: the 5th BIOT fixture, the realdata/unit split of the harness tests, the
  installed-package oracle hash, and Q10 enforced in `shortcut_census.py`. SPEC §2.4 NC-E013–E017 added by the owner
  (`2985e9f`).

## 2026-12-19 — NC-V2-001 Module B: frozen-embedding bridge, ESFR, GPU extractor

- New: `src/eeg_nullcheck/fm/embeddings.py`, `src/eeg_nullcheck/fm/models.yaml`, `scripts/extract_fm_embeddings.py`,
  `scripts/fm_extract_requirements.txt`, `scripts/export_fm_container.py`, `docs/FM_EXTRACTION.md`,
  `tests/unit/test_fm_embeddings.py` (30), `tests/realdata/test_fm_embeddings_real.py` (16). `contamination.py`
  gains `canonical_ids()`. Plan §3.8 lists every difference from the pre-registered §3 text. No locked file changed.
- What the module does:
  - `export_container` writes the EEG bytes and per-epoch SHA-256 digests, with no labels or subject ids.
  - `verify()` raises NC-E016 before any probe. It checks the npz SHA-256 and format, `container_sha256`, the task
    digests epoch for epoch, the P5 digests, and the model block against the P7 card.
  - `FrozenEmbedding` and `make_fm_lr` give a linear probe through the v2 harness. `identity_report` adds the
    Q6 pooled P3-only diagnostic.
  - `esfr()` is context only, with paired subject-bootstrap CIs from the locked `subject_bootstrap`.
- Real-data checks on BNCI2014_001 s1 (and s1–2 for ESFR):
  - frozen lookup of the locked psd-lr features (engine L1, `<f8`) gives a report identical to locked `audit()` with
    psd-lr, timestamps, runtimes and the estimator repr stripped;
  - ESFR is exactly 1 with CI [1, 1] for identical features;
  - each edited copy (digest flipped, epochs reordered, row missing, container hash, `n_epochs`, NaN row, wrong
    SHA, missing sidecar) raises NC-E016 before any probe starts.
  No score was printed or stored outside pytest.
- Extractor scratch smoke test, not committed and not in `.venv`:
  - Python 3.12 venv in the session scratchpad with braindecode 2.1.0 and torch 2.16.0 (CPU);
  - every roster class built from its constructor with no weights downloaded, on the real BNCI s1 export;
  - the five channel-compatible models produced task and P5 embeddings, and `.venv` `verify()` accepted every file
    with its real P7 card;
  - MIRepNet's 45-channel template is missing channels on D-A, D-B and D-C, so the extractor writes
    `SKIPPED (channel map)` (owner Q15).
- Pins: torch 2.16.0's Linux wheel depends on CUDA 13 libraries, and numpy 2.5.5 and scipy 1.18.1 have no Python 3.11
  wheels, so the GPU host needs Python 3.12 or later. Whether the wheel has sm_75 (T4) kernels was not checked; the
  extractor refuses with a message and `--device cpu` is the fallback.
- Note for Module C: `FrozenEmbedding` keeps each table as float64 for the whole process. The census should clear
  `embeddings._TABLES` between models.
- Commands: `.venv/bin/pytest -q` → 253 passed, 346 warnings in 771.88 s; `ruff check src tests scripts examples` →
  all checks passed; `mypy --strict src/` → no issues in 39 source files.

## 2026-12-19 — NC-V2-001: owner decisions Q13–Q16 applied to Module B extraction

- `models.yaml`: `owner_status: approved`; µV for all six models with `unit_source` (`card_documented` for
  signal-jepa, `assumed_uV_unverified` for the rest; Q13); no extra preprocessing (Q14); MIRepNet stays SKIPPED
  without interpolation (Q15); `channel_synonyms` = IFCN 1991 T3→T7, T4→T8, T5→P7, T6→P8 only (Q16).
- Extractor: a synonym is used only when the model vocabulary lacks the recording's name, has the synonym, and the
  recording has no channel of that name. The npz provenance logs `channels.renamed`, `recording_names`,
  `synonym_map`, and `unit_source` on the scale step. `embeddings.verify()` gains `check_channels`: NC-E016 for any
  rename outside the map or any recording name not in the audited container.
- Scratch check (Python 3.12 venv outside `.venv`, installed from `scripts/fm_extract_requirements.txt`; `check_pins`
  passes): with braindecode 2.1.0's own vocabularies on the ds004504 channel names, EEGPT and Signal-JEPA use 19/19
  channels with exactly the four renames; CBraMod, LaBraM and STEEGFormer use 19/19 with none; MIRepNet is SKIPPED.
- Tests: 3 new unit tests (synonym map, selection, `check_channels`). `.venv/bin/pytest -q` → 256 passed, 346
  warnings in 807.29 s; ruff all checks passed; `mypy --strict src/` no issues in 39 source files.

## 2026-12-19 — NC-V2-001: Mac container exports for the first GPU extraction batch

- At `781de88`: `scripts/export_fm_container.py --config configs/demo/<name>.yaml --out ~/data/nullcheck-fm` for ds004504, bnci2014_001, lee2019_mi, then the `git archive` extractor folder (docs/FM_EXTRACTION.md §2). Data stay outside the repository. No score computed. Values below are read from each `export.json`:
  - `ds004504`: dataset_id ds004504, 26888 epochs, 0 P5 windows, 19 channels, container_sha256 `d2e5a6bcfaa165158b362d11133165c2a056408c01c81933b6c1b38b45028fdc`.
  - `bnci2014_001`: dataset_id BNCI2014_001, 2592 epochs, 2592 P5 windows, 22 channels, container_sha256 `1e4d4c37fba969e81d3be2dbfc83c98c24d061a2f021a26c265f1e5cdd4af87d`.
  - `lee2019_mi`: dataset_id Lee2019_MI, 4000 epochs, 4000 P5 windows, 62 channels, container_sha256 `4a67fe6378e5ab7ba975a19c38b41d63ed1f65a0ea5981179e66b93b453271d0`.
- `/usr/bin/time -l` (log in the session scratchpad): ds004504 76.86 s real, 7087265552 B peak footprint; bnci2014_001 26.48 s, 1971963920 B; lee2019_mi 1254.50 s, 17851823400 B (in swap on this 8 GB Mac, like the v1 D-C build).
- Check: the archived extractor's `load_export` (scratch Python 3.12 venv from the pin file) re-hashed every file and every epoch of all three exports without error; the three archived files are byte-identical to HEAD.
- Expected extractor outcomes from the real channel names: 15 npz, 3 MIRepNet `SKIPPED (channel map)`; EEGPT and Signal-JEPA use 19/19 ds004504 channels via the four logged IFCN renames.

## 2026-12-20 — NC-V2-001: sfreq fallback for configs without a rate (first GPU batch, exit 2)

- Owner report from Colab (torch 2.16.0+cu132, T4): eegpt-pretrained and signal-jepa extracted on all three exports;
  mirepnet-pretrained exited 3 (`SKIPPED (channel map)`, expected, Q15); cbramod-pretrained, labram-pretrained and
  STEEGFormer-base exited 2 because their pinned `config.json` has no `sfreq` (missing or null).
- `models.yaml`: STEEGFormer-base `expected_sfreq` null → 128. Evidence is the P7-pinned card (fixture SHA-256
  `55dcbd85…` = `readme_sha256`): "Preprocessing: notch, 0.1-64 Hz band-pass, 128 Hz, per-channel z-score (E.3)".
  The old evidence line ("none stated") was wrong. braindecode 2.1.0 `steegformer.py` (wheel read in the session
  scratchpad, not installed) states no rate and discards `sfreq` in `__init__`; CBraMod and LaBraM do the same.
  The paper and the GitHub repository were not fetched (CLAUDE.md §9). CBraMod and LaBraM keep 200.
- Extractor: `model_sfreq(config, spec)` uses `config.json` `sfreq` when declared (it must equal `expected_sfreq`),
  else `expected_sfreq`, else refuses. Provenance: `sfreq_source` (`config_json` | `models_yaml_fallback`) on the
  `resample_poly` step, next to `unit_source` on the scale step; `model.config_sfreq` keeps the raw config value
  (null for the fallback). braindecode `from_pretrained` fills `sfreq` from `config.json` only when the kwarg is not
  given; the extractor always passes it.
- Existing GPU outputs (6 npz, written by the `781de88` extractor: `script_sha256 4e67f372…`,
  `models_yaml_sha256 43fae696…`, both equal to `git show 781de88`): `config.json` declared 256 (EEGPT) and 128
  (Signal-JEPA), the unchanged `config_json` path, so no re-extraction. `verify()` checks neither
  `extractor.*` hash nor `sfreq_source`. Scratch `verify()` with the P7 fixture cards (no score):
  - BNCI2014_001 eegpt, signal-jepa: ACCEPTED (2592 epochs, 2592 P5 windows, renames {});
  - ds004504 eegpt, signal-jepa: ACCEPTED (26888 epochs, P5 unsupported, renames T3→T7, T4→T8, T5→P7, T6→P8);
  - Lee2019_MI eegpt, signal-jepa: ACCEPTED (4000 epochs, 4000 P5 windows, renames {}).
- Tests: 2 new unit tests (fallback rules; every roster model has an `expected_sfreq`, STEEGFormer's quoted in its
  card). `.venv/bin/pytest -q` → 258 passed, 346 warnings in 829.03 s; `ruff check src tests scripts examples` → all
  checks passed; `mypy --strict src/` → no issues in 39 source files.

## 2026-12-20 — NC-V2-001: LaBraM use_mean_pooling=false; verify() on all 12 GPU npz files

- Owner report from Kaggle (T4, torch 2.16.0+cu132, extractor `096f865`): cbramod-pretrained and STEEGFormer-base
  extracted on all three exports; labram-pretrained exited 2 on all three, with `fc_norm.weight` and `fc_norm.bias`
  untrained outside the head (braindecode 2.1.0 default `use_mean_pooling=True`). The owner checked on the Kaggle GPU
  that `{"use_mean_pooling": False}` builds with `untrained_params == []`.
- `models.yaml` labram-pretrained `init_kwargs: {"use_mean_pooling": false}`. Checked against braindecode 2.1.0
  `labram.py` (the wheel in the session scratchpad, not installed):
  - `True` sets `norm` to Identity and adds an initialised `fc_norm`; the loader drops the checkpoint's `norm.*`.
  - `False` keeps the trained final per-token `norm`, with no `fc_norm`.
  - `return_features` calls `forward_features(return_all_tokens=True)` and returns the patch tokens (CLS excluded)
    as `features`. `EEGModuleMixin` mean-pools them into `embedding`, which is the pre-registered call and pooling.
    The CLS readout documented for `False` belongs to the classification forward, which is never called.
  - 500-sample epochs → 400 samples at 200 Hz → 2 patches; the checkpoint's 16 time slots cover them, so no slot keeps
    its initialization.
- The 12 files on disk are unaffected: none is LaBraM, and `verify()` reads neither `init_kwargs` nor the
  `models.yaml` hash. The new CBraMod and STEEGFormer files record `script_sha256 a7f85e85…` and
  `models_yaml_sha256 4191870a…` (= `096f865`), with `sfreq_source: models_yaml_fallback` (200 and 128 Hz,
  `config_sfreq` null). Scratch `verify()` against rebuilt containers and the P7 fixture cards (no score):
  - BNCI2014_001: cbramod (d 200), STEEGFormer (d 768), eegpt, signal-jepa ACCEPTED (2592 epochs, 2592 P5 windows);
  - ds004504: all four ACCEPTED (26888 epochs, P5 unsupported; IFCN renames only for eegpt and signal-jepa);
  - Lee2019_MI: all four ACCEPTED (4000 epochs, 4000 P5 windows).
- Tests: 1 new unit test pins every model's `init_kwargs`. `.venv/bin/pytest -q` → 259 passed, 346 warnings in
  798.87 s; `ruff check src tests scripts examples` → all checks passed; `mypy --strict src/` → no issues in 39
  source files.

## 2026-12-20 — NC-V2-001: LaBraM extracted; verify() accepts all 15 npz; Module C census stopped (BLOCKED.md)

- Owner report from Kaggle (T4, torch 2.16.0+cu132, `9adccd7` models.yaml SHA-256 `567c38c2…`): labram-pretrained
  extracted on all three exports. `~/data/nullcheck-fm/embeddings/` holds 15 npz, 15 `.sha256` and 3 MIRepNet
  `.skipped.json`.
- LaBraM provenance (read from each npz): `script_sha256 a7f85e85…`, `models_yaml_sha256 567c38c2…`,
  `init_kwargs {"use_mean_pooling": false}`, `sfreq_source models_yaml_fallback` (200 Hz, `config_sfreq` null),
  d 200, `untrained_outside_head []`, channels used 22 / 19 / 62 (BNCI / ds004504 / Lee), no renames.
- Scratch `verify()` against rebuilt containers and the P7 fixture cards (no score): 15/15 ACCEPTED.
  - BNCI2014_001: 5 of 5 (2592 epochs, 2592 P5 windows);
  - ds004504: 5 of 5 (26888 epochs, P5 unsupported; IFCN renames only for eegpt and signal-jepa);
  - Lee2019_MI: 5 of 5 (4000 epochs, 4000 P5 windows).
- Module C census not run. It needs the V2 pre-registration sign-off (plan §5.6, §9 step 4), and
  `scripts/shortcut_census.py` does not exist yet. Logged in `BLOCKED.md`. No FM score computed.

## 2026-12-20 — NC-V2-001: V2 pre-registration packet signed (plan §5.6, §9 step 4)

- `docs/V2_PREREG_PACKET.md` signed by the owner, Varun Bajpai, on 2026-12-20 (all 9 items approved; notes: none).
  **Signed packet SHA-256: `1388c0cf74958a72775aa01592c29a8b556e64bc6fbd57fc8d5463c3afa50ac6`.** The census `plan.json` copies this value (packet §6 rule 1, §8).
- `docs/V2_PREREG_MANIFEST.json` SHA-256 `241bc44fa47824aabbbbfafb9a570d864ac20667bc0ed5cfc68acba32dc44e40`. It
  was generated in the session scratchpad at `479661c` from `~/data/nullcheck-fm`, `models.yaml`, the P7 fixtures
  and `locked.yaml`. All 18 data files (15 npz, 3 `.skipped.json`) were re-hashed against it just before signing:
  0 mismatches, 0 unlisted files.
- Owner decisions recorded in the packet:
  - S1: classical consistency check kept, with exact states and ints, floats within 1e-6 absolute, and printed
    numbers within one unit of their last digit;
  - S2: values only;
  - FH1: accepted with AMBER excluded;
  - non-blind classical rows: accepted;
  - rule 7: descriptive follow-up only;
  - pooled ESFR runs: 10 FM + 2 psd-lr reference.
- Pre-sign check of Rule 6, against the full key tree of the six `results/demo/*/*/nullcheck-report.json`
  (417 leaf paths): `provenance.mne_bids_version` and `provenance.root` (an absolute path, ds004504 only) were
  added to "Not compared". No git, commit, platform or sklearn/numpy/scipy field exists in those reports.
- P7, run offline on the pinned fixtures, reproduces all 18 §2.5 roster × dataset states. No FM score was computed.
  `scripts/shortcut_census.py` is not written yet (next step: plan §9 step 5).

## 2026-12-20 — NC-V2-001: Module C census built and tested (plan §9 step 5); live census NOT run

- New: `src/eeg_nullcheck/fm/census.py` (logic), `scripts/shortcut_census.py` (thin CLI), `tests/unit/test_census.py`.
  `fm/harness.py`: additive only. With `record_fits=True`, `run_audit` provenance (never the report) gains
  `fit_log`: per logged fold fit, the row counts, train/test disjointness and index SHA-256s, for the Rule 7 hygiene
  audit. No locked or owner-maintained file was touched.
- Packet §6 rules as implemented:
  1. `plan.json`: the signed packet SHA-256 (`1388c0cf…`, which must also appear in this RUNLOG), the manifest
     (`241bc44f…`, pinned by the packet), every manifest `repo_files` hash, every `eval/LOCK.sha256` line, the
     locked values, the 30 P7 fixture files, the 18 embedding files (sidecars included, no unlisted file allowed),
     the six v1.0 classical reports (via `results/demo/SHA256SUMS`), the demo configs, and 36 ordered units
     (21 audited + 3 MIRepNet P7-only + 12 pooled P3). Any drift raises `PinDrift` (an `MissingDataError`, NC-E000).
     A resume with a different plan raises `PlanChanged`. A rebuilt container must equal its pinned
     `container_sha256`.
  2. `verify()` before every FM unit (15 task + 10 pooled). No except clause in `census.py` catches a NullCheck error
     (AST test).
  3. Rows are never dropped: MIRepNet shows `SKIPPED (channel map)` with its reason and P7 state, and D-A P5 shows the
     locked `SKIPPED (no pre-cue windows (no cue onsets))`.
  6. Field-by-field comparison with `results/demo/*/*/nullcheck-report.json`. The masked-number rule applies to
     every `reason` key (verdict and P6 family reasons) and to `notes`, `deviations` and `not_scored`. Every other
     string is exact. A failure stops the census and writes the first differing path to BLOCKED.md.
  7. An idempotent BLOCKED.md entry with a hygiene audit. A logged fit with train/test overlap stops the census.
  9. `census.lock` (O_CREAT|O_EXCL; a stale lock is reported, not removed), dataset-major order, writes via
     tmp → fsync → os.replace with done.json last, n_jobs=1. P7 runs live once per card, and the fetched bytes go to
     `units/_p7/` and are replayed on resume. A card whose commit, README SHA or P7 states differ from the
     pre-registered ones stops with `CardRevisionMismatch`.
- Pins checked on this machine with `build_plan()` (hashing only, nothing written): 18/18 data files, 30/30
  fixtures, 20/20 locked files, scope 36 units. No container was built and no score was computed.
- Tests are data-free: real v1.0 reports, real fixtures, and the three `.skipped.json` rebuilt byte for byte from the
  signed manifest. The audit step is a stand-in returning v1.0 classical reports, in tmp only.
  `.venv/bin/pytest -q` → 321 passed, 346 warnings in 927 s (before `test_fit_log_summary_reports_overlap_per_fold`
  was added; the census, AST-gate and oracle-lock tests were then re-run: 65 passed). `ruff check src tests scripts
  examples` → all checks passed. `mypy --strict src/` → no issues in 40 source files.
- Observation for the owner (from the v1.0 JSONs, which are not blind): P1 is RED in all six classical reports
  (D-A and D-C as well as D-B), and P1 uses no estimator. Every FM row will therefore have `summary_state` RED, and
  the Rule 7 trigger cannot fire on any dataset. Packet §6 rule 7 says it applies to D-A and D-C. Not changed.
- Live census command (not run): `.venv/bin/python scripts/shortcut_census.py --data ~/data/nullcheck-fm --out results/census`.

## 2026-12-21 — NC-V2-001: census Rule 6 stop (bnci2014_001/ts-lr, `provenance.manifest`) fixed; live census NOT re-run

- Cause: `scripts/shortcut_census.py` used `export_fm_container.build` as its build hook. That function passes
  `build_moabb` the absolute `REPO/data/MANIFEST.sha256`, while v1.0 `cli.execute` passes
  `Path(os.environ.get("NULLCHECK_MANIFEST", "data/MANIFEST.sha256"))`. `build_moabb` records `str(manifest)`.
  This affects BNCI2014_001 and Lee2019_MI only. ds004504 is built by `build_bids`, which takes no manifest.
- Fix: `export_fm_container.build(cfg, manifest=None)`. The default (None → env, else absolute) is unchanged, so an
  export stays as before: the pinned `export.json` files record the absolute path, and their SHA-256s still match the
  signed manifest (3/3 checked). New `shortcut_census.census_build` passes the manifest as `cli.execute` does, and
  `Hooks(build=census_build)` uses it. The census must be run from the repo root, as the v1.0 CLI was.
- Pins: `container_sha256` does not hash provenance, and the census verifies the same manifest file. A fresh
  `build_plan()` (hashing only, no unit run) is byte-identical to `results/census/plan.json` (SHA-256
  `b6b5fc593362b17841bd198f2ac88cb394086c75de0c01e94f1c438c64affc5a`). `unit_complete` holds for 8/8 ds004504
  units, checked by file hashes only; no ds004504 report or score was opened. Not modified: the packet, the manifest,
  Rule 6, configs, `src/`.
- Test: `tests/unit/test_census.py::test_census_build_records_the_v1_manifest_path`. The builders are recorders, so
  no data is loaded. For BNCI2014_001 and Lee2019_MI: census path == both v1.0 reports' `provenance.manifest` ==
  `data/MANIFEST.sha256`, and it resolves to the export's file. All other build arguments are identical. ds004504
  calls are identical.
- Commands: `.venv/bin/pytest -q tests/unit/test_census.py tests/test_oracle_lock.py tests/test_no_synthetic.py` →
  66 passed. `.venv/bin/ruff check src tests scripts examples` → all checks passed. `.venv/bin/mypy --strict src/` →
  no issues in 40 source files. `.venv/bin/pytest -q` → 323 passed, 346 warnings in 840 s.
- BLOCKED.md 2026-12-21 Rule 6 entry marked resolved. Next (owner): from the repo root,
  `.venv/bin/python scripts/shortcut_census.py --data ~/data/nullcheck-fm --out results/census` resumes at
  bnci2014_001/ts-lr.

## 2026-12-21 — NC-V2-001: live Module C census complete (plan §9 step 5, part C); artifacts committed

- Run by the owner from the repo root (started 2026-12-20; resumed after the 2026-12-21 Rule 6 fix):
  `.venv/bin/python scripts/shortcut_census.py --data ~/data/nullcheck-fm --out results/census`.
  `census.lock` was removed at exit. No unit or aggregate was recomputed in this session.
- Artifact SHA-256s (all under `results/census/`):
  - `plan.json` `b6b5fc593362b17841bd198f2ac88cb394086c75de0c01e94f1c438c64affc5a` (unchanged since the plan was
    written on 2026-12-20).
  - `census.json` `35e3b6f54bd2de986102729b862f49a1e7f05c6111f08bdb6f3561a5b5a4ccc5`
  - `census.md` `cd6976c18ac0aa15faa44415b9f46c1713599be5c367a455014a096a8bfe7f16`
  - `census.svg` `d7bd8f34c30c66c0dba4f6e58c6cbea5c9b3bb45bdf6ea521af5b84a44725e01`
- Consistency checks (read-only, scratch script, nothing in `results/` written):
  - `plan.json` pins the signed packet `1388c0cf74958a72775aa01592c29a8b556e64bc6fbd57fc8d5463c3afa50ac6` and the
    manifest `241bc44f…`. `census.json` `plan_sha256`, `packet_sha256`, `manifest_sha256` and `oracle` equal
    `plan.json`. A fresh `build_plan()` (hashing only) is byte-identical to `plan.json`, so no pinned input drifted
    during the run.
  - 36/36 plan units pass `unit_complete`. Each `done.json` file hash equals the file on disk and the `units` entry in
    `census.json`. No file under `units/` is unlisted.
  - `census.json` rows: 24 in plan order, 8 per dataset, 21 `AUDITED` and 3 `SKIPPED (channel map)` (MIRepNet).
    `pooled_identity_runs`: 12.
  - Rule 6 (`census.json` `consistency`): 6/6 classical units passed, 0 differences in
    5830 + 5830 + 3049 + 3049 + 3081 + 2874 = 23,713 compared values (ds004504, bnci2014_001, lee2019_mi; ts-lr,
    psd-lr). Each `v1_sha256` equals `results/demo/SHA256SUMS`, `plan.json` `v1_reports` and the file on disk.
  - P7 (`census.json` `p7_cards`): 6/6 live cards (fetched 2026-12-20 15:57Z) match the manifest revision and
    README SHA-256.
  - Rule 7 (`census.json` `surprising_cells`): empty. BLOCKED.md was not changed by the run. This is as predicted in
    the 2026-12-20 entry: P1 is RED in every audited row, so `summary_state` is RED in 21/21 rows.
  - Pure aggregation: `aggregate()` run on a scratch copy of `results/census/` reproduces `census.json`, `census.md`
    and `census.svg` byte for byte. `census.md` states the plan and packet SHA-256s.
- Every census number is in `results/census/census.json`, copied from `results/census/units/*/*/nullcheck-report.json`
  (or `esfr()` over them). None is retyped here.
- Committed: all of `results/census/` (plan, aggregates, 36 unit folders and `units/_p7/`, 115 files, 4.6 MB).
  Neither `.gitignore` nor plan §5.4/§9 excludes `units/`. The unit reports are the JSON sources that CLAUDE.md §6
  requires, and the hashes in `census.json` refer to them. As in `results/demo/`, the reports' provenance holds
  absolute local paths. They are not rewritten, because that would break the pinned hashes. The P6 null cache stays
  in the ignored `results/cache/`.
- Git state before the commit: no tracked file modified, and the only untracked files were under `results/census/`.
- Commands: `.venv/bin/pytest -q` → 323 passed, 346 warnings in 797 s. `.venv/bin/ruff check src tests scripts examples` →
  all checks passed. `.venv/bin/mypy --strict src/` → no issues in 40 source files.

## 2026-12-21 — NC-V2-001: Module D (plan §9 step 5, part D): `action.yml`, `tests/unit/test_action.py`, RFC outlines

- **`action.yml`** (composite, repo root). It gates an existing report and runs no audit. Inputs: `report` and `fail-on`
  (RED|AMBER, default RED). They reach the inline stdlib-only `python3` script only through `env`
  (`NULLCHECK_REPORT`, `NULLCHECK_FAIL_ON`, `NULLCHECK_LOCK`). No `${{ }}` appears in the `run` text. Exit codes: 0 pass,
  1 `summary_state` ≥ `fail-on`, 2 report rejected.
- **Differences from the plan §6.1 sketch** (recorded here and in the `action.yml` header; `docs/V2_FM_PLAN.md` is not
  edited, see below):
  - The expected oracle hash is the `src/eeg_nullcheck/core/locked.yaml` entry of `eval/LOCK.sha256` in the action's
    checkout (`github.action_path`), per the owner's instruction of 2026-12-21. Nothing is installed, so
    `setup-python`, the pip install and the `version` input are dropped. The caller's `uses:` ref fixes the oracle.
  - This also avoids pinning `actions/setup-python` to a commit SHA, which could not be looked up offline (CLAUDE.md §9).
  - Fail-closed: a `summary_state` other than GREEN/AMBER/RED exits 2. The sketch's `order.get(s, 0)` would pass
    `SKIPPED` as GREEN, which SPEC §4.3 forbids. The committed census `pooled-p3_*` reports are `SKIPPED`.
  - A missing or malformed report, a missing `oracle` or `summary_state`, an unreadable LOCK file or a bad `fail-on`
    exits 2 with a message, not a traceback. No strict mode, because §6.1 specifies none.
- **`tests/unit/test_action.py`** (35 tests). The script is extracted from `action.yml` and run in a subprocess:
  - on the six committed `results/demo/*/*/nullcheck-report.json` and
    `results/census/units/bnci2014_001/fm_STEEGFormer-base@150c4156e07b/nullcheck-report.json`, read-only, × both
    `fail-on` values. Expected codes follow from each report's own `summary_state`. All seven are RED, so every case
    exits 1;
  - on `results/census/units/bnci2014_001/pooled-p3_psd-lr/nullcheck-report.json` (`SKIPPED`), which must exit 2;
  - on `tmp_path` copies of a real demo report with one field changed or removed, for the GREEN/AMBER/RED × fail-on
    threshold matrix (no committed report is GREEN or AMBER), oracle hash altered, `oracle`/`summary_state` removed,
    and bytes truncated; also a non-object report, a missing report, a missing LOCK file, a LOCK entry differing from
    the report, and invalid `fail-on` values;
  - on the env wiring: inputs only via `env`, and no `${{` in `run`.
  - Nothing under `results/` is written.
- **RFC outlines (drafts; nothing sent upstream):**
  - `docs/rfc/braindecode_training_data.md`: gaps observed in the committed `tests/fixtures/hf_cards/` snapshots.
  - `docs/rfc/moabb_evaluation_hook.md`: moabb 1.7.2 inspected locally in `.venv`. All evaluations take
    `cv_class`/`cv_kwargs`, but the within-session indices are local to a per-session slice
    (`metadata[ix].reset_index(drop=True)`) and are not returned. `nemar_id` is set on 156 of 161 concrete dataset
    classes, with no OpenNeuro attribute. This corrects plan §6.3's premise that accessions are "not exposed
    uniformly": the open gap is what `nemar_id` means (NC-34: Lee2019_MI's bytes come from GigaDB).
- **Not edited: `docs/V2_FM_PLAN.md`.** The signed `docs/V2_PREREG_MANIFEST.json` pins it in `repo_files` (SHA-256
  `13790e28d7d6fee58b86f1792b29f1a46b5f4ef767946e0422df915946296f58`), and `fm/census.py` `build_plan` checks it with
  `expect_sha256`. An edit would break the pre-registration pin. The requested §7 note goes to the owner instead:
  `configs/census/plan_v2.yaml` was never created. It is superseded by `docs/V2_PREREG_MANIFEST.json` (pinned by the
  signed packet) and `results/census/plan.json` (built from it by `fm/census.py`).
- **SPEC §2.4 (owner-only, not edited).** The NC-E013–E017 rows from owner commit `2985e9f` sit after the "Every error
  is a subclass…" paragraph, so they render outside the table. A proposed diff moves them under NC-E011 and aligns each
  row with the raise sites in `src/eeg_nullcheck/fm/` (`contamination.py`, `census.py`, `embeddings.py`,
  `harness.py`). It was handed to the owner in session. NC-E012 (`ContainerInvalid`) has no SPEC row either; not proposed.
- No number was produced. No file under `results/`, `docs/V2_PREREG_PACKET.md`, `eval/LOCK.sha256` or SPEC.md changed.
- Commands: `.venv/bin/pytest -q tests/unit/test_action.py` → 35 passed. `.venv/bin/ruff check src tests scripts
  examples` → all checks passed. `.venv/bin/mypy --strict src/` → no issues in 40 source files. `.venv/bin/pytest -q` →
  358 passed, 346 warnings in 793 s.

## 2026-12-21 — NC-V2-001: V2 release prep (README census/Action/RFC sections, version 2.0.0)

- **Pin check (read-only).**
  - `README.md`, `pyproject.toml`, `src/eeg_nullcheck/__init__.py` and `.github/workflows/ci.yml` are not pinned in
    `eval/LOCK.sha256`, `docs/V2_PREREG_MANIFEST.json` `repo_files` or `results/census/plan.json`. The only `README.md`
    keys in `plan.json` are the model-card fixtures under `pins.fixtures`.
  - `plan.json` and the manifest contain no `1.0.0`.
- **Version 1.0.0 → 2.0.0** (`pyproject.toml`, `eeg_nullcheck.__version__`). `__version__` feeds:
  - `oracle.version` in new reports. Census Rule 6 already ignores this field (`fm/census.py` ignore list), and the
    v1.0 demo reports record `0.1.0.dev0`;
  - the in-memory engine L1 key (`probes/engine.py`, cache only);
  - the P6 null-cache key (`fm/harness.py` `numeric_versions`), so existing `results/cache/` entries will miss and
    recompute. The cache is ignored by git; all 36 census units are complete;
  - the `nullcheck_version` field of new `export.json` files. `verify()` does not compare it.
  - `aggregate()` reads only the stored unit reports. The oracle (`eval/LOCK.sha256`) is unchanged.
  - The `.venv` editable-install metadata still reads 1.0.0 until `pip install -e .`; no code reads it.
- **README:**
  - `## Foundation-model shortcut census (NC-V2-001)` after the demo results. It links the signed packet (SHA-256
    re-checked: `1388c0cf…`), `census.md` and `census.json`, and embeds `census.svg`;
  - the four P7/ESFR non-claims, copied verbatim from `census.md`;
  - `## GitHub Action (CI report gate)` and `## Upstream RFC drafts (not submitted)`.
- **Sources of the README numbers:** every one was recomputed from `results/census/census.json` `rows`/`consistency`
  in a read-only scratch script, not retyped from `census.md`:
  - 21 AUDITED rows, all RED. Rule 6: 23,713 values, 0 differences, 6/6 passed.
  - D-A FM headline 0.697–0.798, honest 0.599–0.688, tax 9.4–11.0, P3 subject-ID 0.501–0.744 (chance 0.015).
  - D-B/D-C FM headline 0.497–0.541 (chance 0.5), tax −3.8 to 2.6, P5/P6 N/A ("headline near chance").
  - Pooled ESFR 0.552–0.937 (four FMs); `signal-jepa` ESFR 0.127–0.132.
  - MIRepNet 30/24/9 of 45 channels missing.
- **Correction of a requested phrase:** "signal-jepa near chance on subject identity" was not written. Its P3
  subject-ID accuracy is above chance on every dataset:
  - D-A 0.123 vs 0.015 (`results/census/units/ds004504/fm_signal-jepa@d7ce10fd888f/nullcheck-report.json`
    `probes.P3.metrics`);
  - D-B 0.216 vs 0.111 and D-C 0.212 vs 0.100 (`results/census/units/{bnci2014_001,lee2019_mi}/pooled-p3_fm_signal-jepa@d7ce10fd888f/nullcheck-report.json`).
  - The README says its identity signal is far below the log-PSD reference.
- **CI (`.github/workflows/ci.yml`, not edited).** The data-free steps were run on a fresh `git clone` of `01609ce`,
  with `HOME` set to an empty folder and `PYTHONPATH` set to the clone's `src`. Results: no-synthetic + oracle lock
  2 passed; `tests/unit` 271 passed (including `test_census.py` and `test_action.py`); ruff clean; mypy clean.
  - A `uses: ./` self-test step was not added. Every committed report fails the gate (RED, or SKIPPED → 2). A
    composite step's outcome cannot distinguish exit 1 from 2, so `outcome == failure` would also pass on broken
    wiring. A meaningful pass control would need an altered report copy in CI. `tests/unit/test_action.py` already
    covers the exit codes.
- No number was computed. No file under `results/`, `docs/V2_PREREG_PACKET.md`, `docs/V2_PREREG_MANIFEST.json` or
  `eval/LOCK.sha256` changed.
- Commands: `.venv/bin/ruff check src tests scripts examples` → all checks passed. `.venv/bin/mypy --strict src/` → no
  issues in 40 source files. `.venv/bin/pytest -q` → 358 passed, 346 warnings in 830 s (version 2.0.0).

## 2026-12-21 — v2-deliverables: NC-V2-001 preprint, RFC audit + checklist, PyPI dry-run audit (branch `v2-deliverables`)

- **Branch** `v2-deliverables` off `master` at `db31d28`, the commit tag `v2.0.0` points to. Not pushed. Nothing was
  uploaded to PyPI, and no issue, discussion or PR was opened upstream.
- **Pins (read-only; all byte-identical to `git show v2.0.0:<path>`).** `docs/V2_PREREG_PACKET.md` `1388c0cf…`,
  `eval/LOCK.sha256` `9eb02604…`, `results/census/plan.json` `b6b5fc59…`, `results/census/census.json` `35e3b6f5…`,
  `results/census/census.md` `cd6976c1…`, `results/census/census.svg` `d7bd8f34…`. `git diff v2.0.0 --stat` over
  `results/`, the packet, the manifest and `eval/` is empty.
- **Preprint (`paper/`).**
  - `scripts/build_paper_assets.py` writes `paper/generated/macros.tex` (602 macros, each with a source comment naming
    its `census.json`/`plan.json` path or installed-package field), `tables.tex` (D-A, D-B, D-C, Rule 6, FH1–FH4),
    `fig1_shortcut_tax.pdf` and `fig2_esfr_vs_task.pdf` (vector; P7 states as text and marker shape). It asserts the
    prose preconditions (e.g. 4 above-chance FMs on D-A, every D-B/D-C FM near chance) and stops if any fails. Output
    is byte-deterministic: macros `595a3c80…`, tables `132e9b89…`, fig1 `0b402941…`, fig2 `1b483918…`.
  - `paper/main.tex` prints no number by hand: every value is a macro or comes from `tables.tex`. `paper/references.bib`
    holds 13 `% VERIFY_CITE:` flags, one above each entry with a detail not readable locally. The braindecode
    authors/title/DOI come verbatim from the identical citation block in 10 committed card fixtures; only its year is
    flagged.
  - `scripts/verify_paper.py` (independent re-parse of `census.json`/`plan.json`, unit report SHA-256s and the six
    pins; rebuilds the assets into a temp dir and byte-compares; checks verbatim non-claims, the AI disclosure, banned
    words, hand-typed census numbers, cite keys, and the TeX log): **991 checks passed, 0 failed**. A deliberate
    tamper test (one macro altered, one census decimal typed into `main.tex`) was caught (3 failures), then reverted.
  - Compiled with Tectonic 0.16.9 into a scratch dir: 15 pages, 0 errors, 0 undefined references/citations, 0
    overfull hboxes; one underfull hbox in the bibliography (badness 4846). BibTeX warns "empty year" for entries
    whose year was not invented. `paper/main.pdf` committed.
  - **Network:** Tectonic fetched its TeX bundle files (e.g. `lmodern.sty`) read-only from its bundle server; this is
    package installation under CLAUDE.md §9. No other network access.
- **RFCs (`docs/rfc/`).** `scripts/audit_rfcs.py` re-checks every factual claim against the SHA-verified card
  fixtures, the P7 source and installed moabb 1.7.2: **96 passed, 0 failed**.
  - Corrections: (1) moabb result records hold counts, never indices, and `WithinSessionEvaluation` yields one
    fold-averaged record per session unless `cv_class` defines `get_metadata` (the draft said "scores per fold").
    (2) The `nemar_id` count is now defined as public non-abstract `BaseDataset` subclasses exported by
    `moabb.datasets`: 156 of 161 (a walk over all subclasses, including base and private classes, gives 164 of 190).
    (3) The braindecode accessor name `model.card_data.training_data` was removed: braindecode is not installed here,
    so the existing accessor was not inspected. (4) The P7 cross-check is described as README `datasets:` vs Hub
    `cardData.datasets`, as `parse_card` implements it.
  - Every internal link is pinned to `https://github.com/MACVXACE/eeg-nullcheck/{blob,tree}/v2.0.0/…`, and each
    target is checked to exist at the tag. Both files keep "draft outline, not yet submitted upstream".
  - `docs/rfc/SUBMISSION_CHECKLIST.md`: target repository/tab, title, body mapping, the checks passed, and the
    pre-posting items (the MOABB outline's own §4 says its code backing must be written first).
- **PyPI dry run (no upload).** sdist + wheel built with `uv build` from a clean `git archive v2.0.0` in a scratch dir
  (wheel `bb8e45c3…`, sdist `e78631c9…`). `uvx twine check --strict` (twine 7.0.0): both PASSED. Fresh Python 3.12
  venv with the wheel: `import eeg_nullcheck` → `2.0.0`; `eeg-nullcheck --help` exit 0; `core/locked.yaml`,
  `fm/aliases.yaml` and `fm/models.yaml` present in the wheel. Findings: no `LICENSE` file in the repository (BSD-3-Clause
  requires the notice to travel with redistributions); no `[project.urls]`; no classifiers; `license = { text = … }`
  instead of the PEP 639 SPDX string + `license-files`; README has 2 relative images and 15 relative links, which
  break on PyPI; the sdist ships `results/`, `reports/`, `.claude/settings.json` and `BLOCKED.md` (2.75 MB);
  `eeg-nullcheck demo` outside a checkout runs zero units, exits 0 and writes a `results/provenance.json` with empty
  `runs`. Verdict: do not publish 2.0.0 as-is; cut 2.0.1 (owner decision; nothing changed here).
- Commands: `.venv/bin/ruff check src tests scripts examples` → all checks passed. `.venv/bin/mypy --strict src/` →
  no issues in 40 source files (the three new scripts also pass `mypy --strict`). `tests/test_no_synthetic.py` +
  `tests/test_oracle_lock.py` → 2 passed. `.venv/bin/python scripts/verify_paper.py` → 991 passed, 0 failed.
  `.venv/bin/python scripts/audit_rfcs.py` → 96 passed, 0 failed.
  `.venv/bin/pytest -q` → 358 passed, 346 warnings in 940.80 s (same count and warnings as v2.0.0).

## 2026-12-21 — v2-deliverables polish: citations resolved, figure padding, checklist tabs, v2.0.1 packaging, fail-closed `demo`

- **Pins (read-only, re-checked; all byte-identical to tag `v2.0.0`, which still points to `db31d28`):** packet
  `1388c0cf…`, LOCK `9eb02604…`, plan `b6b5fc59…`, census.json `35e3b6f5…`, census.md `cd6976c1…`, census.svg
  `d7bd8f34…`. `git diff v2.0.0 --stat` over `results/`, the packet, the manifest and `eval/` is empty.
- **Citations.** All 13 `% VERIFY_CITE:` flags in `paper/references.bib` were resolved with bibliographic details the
  owner supplied from primary sources (release years, full author lists, titles, DOIs, volumes, article numbers).
  Each entry's `Source:` comment says which fields were also checked locally:
  - ds004504: every field agrees with `~/data/ds004504/dataset_description.json` (Name, the 11 Authors in order,
    License CC0, DatasetDOI v1.0.9, data descriptor) and `CHANGES` (`1.0.9 2026-05-20`);
  - tangermann2012: the moabb 1.7.2 `BNCI2014_001` docstring lists the first 11 of the 18 authors, in the same order;
  - lee2019: the `Lee2019_MI` docstring gives the first six authors and the last;
  - the installed versions match the owner's release notes: mne 1.13.2, scikit-learn 1.10.0, pyriemann 0.12,
    mne-bids 0.21.0, moabb 1.7.2;
  - braindecode authors/title and the 17699192 DOI are verbatim in 10 committed card fixtures.
  Not checkable offline: the remaining years, the Zenodo concept DOIs (moabb 10034223, braindecode 8214376), the arXiv
  details, leakproof's author, and Brookshire et al. (owner-supplied). `unsrtnat` omits `doi` for `@misc`, so the two
  concept DOIs are also given as links in `howpublished`.
- **`\ncNullcheckVersion`** now comes from `git show v2.0.0:src/eeg_nullcheck/__init__.py` (the release that ships the
  census), not the working tree; `verify_paper.py` checks it against `git show v2.0.0:pyproject.toml`. It stays
  `2.0.0` after the 2.0.1 bump, and `macros.tex` is byte-identical before and after the bump (`3ea23d7d…`). The
  census unit reports themselves record `oracle.version` `1.0.0` (computed before the release bump).
- **Figures:** both saved with `bbox_inches="tight", pad_inches=0.15`. Measured on a 115 px/in render: top margin
  above the legend 0.148 in (fig1 and fig2), other sides ≥ 0.295 in; the fig1 legend no longer touches the left
  edge. fig1 `e91301cf…`, fig2 `d4508e72…`.
- **Paper:** Tectonic 0.16.9, 15 pages, 0 errors, 0 undefined references/citations, 0 overfull hboxes; BibTeX warns
  "empty year" only for the six model-repository entries. `verify_paper.py`: 991 passed, 0 failed; 0 `VERIFY_CITE`
  markers in `references.bib` and `main.tex`.
- **RFC checklist:** braindecode → Discussions or Issues (both enabled, owner-checked); MOABB → Issues, with the §4
  "code backing first" blocker kept. `audit_rfcs.py`: 96 passed, 0 failed.
- **v2.0.1 packaging (pyproject.toml, `__version__`):**
  - `LICENSE` added (BSD-3-Clause; the body is byte-identical to the installed contourpy 1.4.0 BSD-3-Clause text, with
    copyright "2026, Varun Bajpai");
  - PEP 639 metadata: `license = "BSD-3-Clause"` and `license-files = ["LICENSE"]`. The build requirement is raised to
    `hatchling>=1.27`, the first release with PEP 639 `license-files`;
  - `[project.urls]`;
  - 11 classifiers, all valid in `trove-classifiers` and none deprecated. Python 3.12/3.13 are listed from local
    wheel smoke tests and 3.15 from CI and the full suite; 3.14 is not listed because nothing tests it;
  - an sdist `include` list.
- **README:** the 15 relative links (14 unique) and 2 relative images now use `blob/v2.0.0/` and
  `raw.githubusercontent.com/…/v2.0.0/` URLs. Every target exists at the tag. The AI disclosure is unchanged.
- **`demo` fail-closed (`cli.py`, not a locked file):** `demo_plan` raises `MissingDataError` (NC-E000) when
  `configs/demo/` holds no `*.yaml`, before anything is written. New test
  `tests/unit/test_cli_unit.py::test_demo_fails_closed_outside_a_checkout`: it fails on the old `cli.py` ("DID NOT
  RAISE") and passes on the fix.
- **`.github/workflows/publish.yml`:**
  - triggers: release published, plus `workflow_dispatch` as a build-only dry run (the publish job has
    `if: github.event_name == 'release'`);
  - build job: Python 3.12, pinned `build==1.6.1` and `twine==7.0.0` (new workflow-only tools, pinned per §5),
    `twine check --strict`, and an sdist/wheel content check;
  - publish job: environment `pypi`, `id-token: write`, `pypa/gh-action-pypi-publish@release/v1`.
- **Dry run (scratch dir, deleted afterwards; no upload):** `pyproject-build` 1.6.1 → wheel 123,887 B (`3c5c8acc…`),
  sdist 116,052 B (`01631785…`; was 2,751,365 B at 2.0.0). The sdist has 50 entries: 43 under `src/`, plus
  `LICENSE`, `README.md`, `SPEC.md`, `eval/LOCK.sha256`, `pyproject.toml`, `PKG-INFO` and `.gitignore`. It contains
  no `.claude/`, `results/`, `reports/`, `paper/`, `tests/`, `docs/` or `BLOCKED.md`. The wheel carries
  `dist-info/licenses/LICENSE`. `twine check --strict`: both PASSED. Fresh venvs on Python 3.12 and 3.13:
  `__version__ == "2.0.1"`; `eeg-nullcheck --help` exits 0; `eeg-nullcheck demo` in an empty directory exits 1 with
  NC-E000 and writes nothing. The `.venv` editable-install metadata still reads 2.0.0 until `pip install -e .`; no
  code reads it.
- Commands: `.venv/bin/ruff check src tests scripts examples` → all checks passed. `.venv/bin/mypy --strict src/` →
  no issues in 40 source files (the new scripts also pass). no-synthetic + oracle lock → 2 passed.
  `scripts/verify_paper.py` → 991 passed, 0 failed. `scripts/audit_rfcs.py` → 96 passed, 0 failed.
  `.venv/bin/pytest -q` → 359 passed (358 + the new demo test), 346 warnings (unchanged) in 905.88 s.

## 2026-12-22 — Preprint DOI & upstream RFC log
- Published `NC-V2-001` preprint on Zenodo: https://doi.org/10.5281/zenodo.25504703

## 2026-12-22 — Braindecode RFC submitted upstream
- Opened follow-up to #1816 on `braindecode/braindecode`: https://github.com/braindecode/braindecode/issues/1965

## 2026-12-24 — NC-V3-001 M1: Windows, check_split, lean install (awaiting gate review)
- **Added:** `src/eeg_nullcheck/{windows,split,findings}.py`; errors NC-E018 to NC-E020; lazy `__init__.py`; a `[v2]` check at
  the start of every CLI command. MNE, mne-bids, MOABB, pyRiemann and matplotlib moved from core to `[v2]`; `dev` includes
  `[v2]`. Version `3.0.0.dev0` until the M5 release. README install line updated.
- **Docs:** `docs/V3_ARCHITECTURE.md` (owner decisions, resolved facts), `docs/PRIOR_ART.md` (splittrace, leakfence, eegauge,
  PhysioTRACE), `docs/TICKETS.md`, `BLOCKED.md` (CLAUDE.md §9 conflict with a proposed diff).
- **New environment, no new project dependency:** `.venv-torch` with torch 2.16.0, braindecode 2.1.0, moabb 1.7.2, for
  `tests_torch/`. `.venv` has no torch or braindecode.
- **Tests:** all 418 collected tests pass (359 existing, unmodified, plus 59 new), run as three pytest processes that cover each
  test exactly once: 12 in 231.77 s, 20 in 427.29 s, 386 in 521.01 s. `tests_torch`: 3 passed. `ruff check` and
  `mypy --strict src/` clean (43 files). Nine deliberate bugs put into a copy of `split.py` were all caught by its tests.
- **Clean install:** wheel plus core dependencies in a fresh Python 3.15 venv. Import and `check_split` work and load none of
  the `[v2]` packages. `run`, `demo` and `report` stop with NC-E018 and write nothing.
- **Incident:** the first full run was cut off when WindowServer hung (watchdog report 01:32). Three pytest processes were
  running at once. Peak memory footprint of the groups in the later run was 8.8 to 11.0 GB each on this 8 GB machine, so run
  the real-data groups one at a time.

## 2026-12-24 — NC-V3-001 M2: no-EEG floors, subject-level uncertainty, compare (awaiting gate review)
- **Added:** `src/eeg_nullcheck/floor.py` (group, position, neighbour) and `evaluate.py` (`check_predictions`, `compare`,
  `sign_flip_p`); `Finding.values` carries the numbers behind each message. No new dependency and no new RNG call site: resampling
  uses the locked `core.stats.subject_bootstrap`.
- **Real-data gate (`tests/realdata/test_evaluate_real.py`):** the `group` floor is exactly 1.0 on ds004504 naive folds, on the
  10-subject subset and on the full A-vs-C set, and below 1.0 on honest folds. A 3-subject BNCI2014_001 test set gets per-subject
  scores and no interval or p. Nine left-out subjects get an interval and an exact p.
- **Tests:** all 450 collected tests pass, in six pytest processes run strictly one after another: 354 in 19.89 s, 5 in 202.26 s,
  25 in 216.09 s, 49 in 324.22 s, 11 in 117.23 s, 6 in 161.03 s. `tests_torch`: 3 passed. `ruff check` and `mypy --strict src/`
  clean (45 files). 13 deliberate bugs in copies of the two files were all caught, one only after a test was added for it.
- **Clean install:** wheel plus core dependencies; `check_predictions` and `compare` run and load none of the `[v2]` packages.
- **M5 note (owner decision):** Stage A covers public OpenEEGBench datasets only. `bcic2020_3` is the only one of them not split by
  subject, so hypothesis V1 rests on it alone.

## 2026-12-24 — NC-V3-001 M3: check_reliance (awaiting gate review; Stage 0 controls pass, kill rule not triggered)
- **Added:** `src/eeg_nullcheck/reliance.py` (`check_reliance`, `Band`, `Channels`) and `scripts/v3_stage0.py`. No new dependency.
  Donor rows come only from the allowlisted `permute_labels_within_run`; no swapped window is saved or used for fitting.
- **Choices fixed on BNCI2014_001 subjects 1-3:** taper 0.2, collateral limit 0.12. The 0.01 band resolution was added after the
  BNCI2014_001 numbers for subjects 4-9 were seen (an unrelated band had an interval starting at 0). It equals the tolerance the
  controls already used and changes no stored verdict.
- **Stage 0 numbers:** `results/v3/stage0/BNCI2014_001.json` (subjects 4-9) and `results/v3/stage0/Lee2019_MI.json` (subjects 1-10,
  used for no choice). All controls pass. On BNCI2014_001 the 50-95 Hz decoder has no usable signal, so its two controls are not
  informative there; both pass on Lee2019_MI. Both files were written before the 0.01 rule; their verdicts agree with it.
- **Tests:** all 479 collected tests pass in seven pytest processes run one after another: 376 in 20.63 s, 5 in 184.63 s, 25 in
  194.55 s, 49 in 331.38 s, 11 in 81.36 s, 6 in 224.20 s, 7 in 92.56 s. `tests_torch`: 3 passed. `ruff check` and `mypy --strict`
  clean. 14 deliberate bugs in copies of `reliance.py` were all caught, four only after tests were tightened. Clean install passes.
- **Cost:** a ds004504-sized input (26888 x 19 x 500, float32, memory-mapped) took 86 s for one band and 20 swaps with a cheap
  decoder, at 1386 MB maximum resident size.
- **Size:** the v3 modules now total about 850 lines, above the blueprint's target of about 700.
- **Approved by the owner 2026-12-24.** The 0.01 floor and the short-window refusal stay; the code is not shrunk to 700 lines. The
  three caveats are in the module docstring, `docs/LIMITATIONS.md` R1-R4 and the blueprint.

## 2026-12-24 — NC-V3-001 M4: PyTorch examples (approved by the owner 2026-12-24)
- **Added:** `examples/braindecode_audit.py`, `examples/openeegbench_audit.py`, `tests_torch/test_examples_torch.py`,
  `scripts/v3_oeb_windows.py`. No change in `src/`.
- **New dependency, `.venv-torch` only:** `open-eeg-bench==0.6.0` and what it requires (34 packages; torch and braindecode
  versions unchanged), to run OpenEEGBench's own code. `.venv`, `pyproject.toml` and the package are unaffected.
- **OpenEEGBench path:** its own `Experiment.run()` with its bcic2a split. A `Training` subclass keeps the learner, because `run()`
  returns only the score. A test asserts that the audited predictions reproduce the score `run()` returned. The windows come from
  local MOABB recordings (4 s at 250 Hz). Loading the Hub's `dataset.zarr/` is not allowed here and was not tested.
- **Bug found by the tests and fixed:** the first version of the loader cut windows 2 s too late (it added the cue offset, but
  MOABB's annotations already start at the cue).
- **Windows of the public OpenEEGBench datasets:** `results/v3/openeegbench_windows.json`. All eight have windows of 3 s or more.
- **Surprising result, cleared:** shared cue order in BNCI2014_001 (`BLOCKED.md`, 2026-12-24).
- **Tests:** 479 tests in seven groups, one after another, all pass (376, 5, 25, 49, 11, 6, 7); `tests_torch`: 6 passed in 337.54 s.
  The first gate run was stopped by the system for low memory after group 5; groups 6 and 7 ran afterwards, and group 1 was
  repeated. `ruff check`, `mypy --strict src/`, clean install and pin diff pass.
- The examples print their results; they store none, so no score is quoted here.

## 2026-12-24 — NC-V3-001 M5: pre-registration signed; Stage A stopped before any result
- **Signed and committed first:** `docs/V3_PREREG.md` (`765177e`), then `scripts/v3_proof.py` (`087a227`), developed on `bcic2a` only.
- **Development checks, `bcic2a` only (scratch):** the position floor, its interval and the repeated label orders match separate
  code; the detectable effects match numerical integration. SciPy's noncentral t gave NaN, so the noncentral F is used.
- **Registered run, attempt 1:** `HF_HOME=<scratch cache> .venv-torch/bin/python scripts/v3_proof.py stage-a results/v3/stage_a.json`
  stopped after 3 s in the input checks: `faced` has 8 classes in the hosted files, 9 configured. No floor computed, no file written
  (`BLOCKED.md`, 2026-12-24). Not rerun. The reliance runs were not started.
- **Tests before each commit:** 376 unit, lock and AST tests pass; `ruff check` and `mypy --strict src/` clean.

## 2026-12-24 — NC-V3-001 M5: Stage A and reliance runs complete (stopped for owner review)
- **Before the run:** `docs/V3_PREREG.md` Addendum 1 and the matching check in `scripts/v3_proof.py` (`ec39e10`). On `bcic2a` the
  results did not change, and each input rule fired on copies with labels removed or changed (scratch).
- **Runs, one after another, all at `ec39e10`:** Stage A (attempt 2, the registered run) -> `results/v3/stage_a.json`; then
  `reliance ... braindecode` and `reliance ... openeegbench` -> `results/v3/reliance.json`. All exit 0. No `dataset.zarr/` file fetched.
- **Predictions:** V1 wrong; P1, P2, P3 and P4 right (`results/v3/stage_a.json`, `registered`). No stop rule fired. By §8 no floor on
  the unseen registered splits is above chance, so floors are not the headline feature. P1 holds, so its stop does not apply.
- **Class counts:** `faced` has 8 labels where 9 are configured; the other seven agree (`class_count_mismatches`).
- **Surprising results, checked:** `BLOCKED.md`, 2026-12-24.
- **Version recorded in the two result files:** `eeg-nullcheck` 2.0.1, from stale install metadata in `.venv-torch`. The code that ran
  was commit `ec39e10`, `3.0.0.dev0`. The files are not edited or rerun. The metadata is refreshed after the results are committed.
- **Approved by the owner 2026-12-24:** the results as they stand, and Addendum 2 (citing `arithmetic_zyma2019` as exploratory).

## 2026-12-24 — NC-V3-001 M5 part 2: adversarial audit, README, verification (stopped for owner review)
- **Environment:** `.venv-torch` install metadata refreshed to `3.0.0.dev0`, without `--no-build-isolation` because `hatchling` is not
  installed there. No package added.
- **Fixed in `src/`, each with a test that failed first:** ids mixing text and numbers (person 1 in training and "1" in test passed as
  two people), missing ids turned into the text "nan", empty ids, infinite sample positions; a refused `check_reliance` printed "No
  errors found"; the evaluated share of windows is now on every reliance line; `E2` names classes missing from the test or training
  rows; `compare` names subjects that lack a class; the two score weightings are stated; reports display as text in notebooks; integer
  `X_test` for band swaps, duplicate `ch_names` and lists are refused; `predict` always gets a contiguous array; logits and lists of
  batches get an actionable message; memory of the collateral check is bounded; `--version`, and no traceback for a missing extra.
- **Tests:** 505 tests in eight groups, one after another, all pass (402, 4, 1, 25, 49, 11, 6, 7); `tests_torch`: 11 passed. `ruff
  check` and `mypy --strict src/` clean. 28 deliberate bugs in the changed lines: 25 caught at first, all 28 after two tests were
  tightened and one was run in `.venv-torch`, where it belongs.
- **Installs:** the wheel with core dependencies only passes the v3 unit tests and the README quickstart on Python 3.12 and 3.15, and
  on 3.12 with numpy 2.0.0, scipy 1.14.0, pandas 2.2.2, scikit-learn 1.5.0 and pyyaml 6.0.1.
- **CI:** new `lean` job (Python 3.12 and 3.15, no extra). The steps of both jobs pass locally on macOS; not yet run on GitHub.
- **New exploratory numbers:** `results/v3/exploratory.json` (`scripts/v3_explore.py`, commit `cc452e9`). They showed that the two
  tasks of `arithmetic_zyma2019` were swapped in earlier text; corrected in `docs/V3_PREREG.md` and `BLOCKED.md`.
- **Registered results:** not rerun and not edited. After the fixes `bcic2a` still gives identical values (scratch).
- **README:** rewritten; `tests/unit/test_readme.py` rebuilds every cited number from `results/v3/` and fails on any number left over.

## 2026-12-24 — NC-V3-001 M5: owner confirmation, branch pushed for CI
- The owner confirmed the Correction to Addendum 2 (`docs/V3_PREREG.md`) and approved pushing `v3-product-pivot` to run CI. No merge,
  tag or version change.

## 2026-12-24 — NC-V3-001 M5: CI job for the `[v2]` extra
- CI run 51599050214 on `d155087`: `lean` (3.12, 3.15) and `checks` passed.
- **New `v2-extra` job** (Python 3.12): `pip install ".[v2]"` without the lock file, help texts, import of the v2 entry points, and a
  re-render of `results/demo/bnci2014_001/ts-lr/nullcheck-report.json` into a temporary folder. The same steps pass locally in a fresh
  environment. No new Python dependency.
- **Actions in `ci.yml`:** `actions/checkout` v4 to v7 and `actions/setup-python` v5 to v7 (both Node.js 24). `publish.yml` is unchanged.

## 2026-12-24 — NC-V3-001 M5: `publish.yml` hardened, no release
- CI run 51604173952 on `c871da3`: all four jobs passed.
- **Version check in the build job:** `pyproject.toml`, `__init__.py`, wheel and sdist must have the same version and, for a release, the
  tag must be `v<version>`. The publish job needs the build job, so a mismatch stops the upload. Tested locally on real builds: 2 matching
  cases pass; 6 mismatches (version not bumped, tag without `v`, wrong tag, one file not bumped (release and dry run), stale wheel) fail.
- **Actions on Node.js 24:** `checkout` v7, `setup-python` v7, `upload-artifact` v4 to v7, `download-artifact` v4 to v8. The download step
  only runs in a real release, so a dry run does not exercise it.

## 2026-12-24 — NC-V3-001 M5: version 3.0.0
- The owner approved the release. On `f1cfb71`, CI run 51619221443 (four jobs) and the `publish.yml` dry run 51619220679 passed.
- **Version `3.0.0.dev0` to `3.0.0`** in `pyproject.toml` and `src/eeg_nullcheck/__init__.py`. Older entries and committed result files
  keep the version they were produced with. Install metadata of `.venv` and `.venv-torch` refreshed; no other package changed.

## 2026-12-24 — NC-V3-001: v3.0.0 released
- **Release commit:** `c607636798e1e54831663b3a970cfc3ad0635897` (tag `v3.0.0`; `master` was fast-forwarded to it). This entry was added after the tag.
- **GitHub release:** https://github.com/MACVXACE/eeg-nullcheck/releases/tag/v3.0.0
- **PyPI:** https://pypi.org/project/eeg-nullcheck/3.0.0/, uploaded by `publish.yml` run 51622209159 (Trusted Publishing; tag and version check
  passed).
- **CI before the tag:** run 51620790194 on the branch and run 51621470874 on `master`, four jobs each, all passed.
- **Live check:** `eeg-nullcheck==3.0.0` from PyPI in a fresh Python 3.12 environment outside the repository. The README quickstart prints
  exactly what the README shows and loads none of `mne`, `moabb`, `matplotlib`, `pyriemann`, `torch`; all seven `v3.0.0` links in the
  README return HTTP 200.
- NC-V3-001 is closed.
