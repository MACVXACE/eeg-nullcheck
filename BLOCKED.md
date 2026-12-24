# BLOCKED / conflicts log

## 2026-12-19 — Gate-3 stop vs release request (owner override, recorded; not blocking)

- **Conflict.** CLAUDE.md §8 step 6: "At a gate (Days 2, 5, 9, 11), write `docs/GATE_N_PACKET.md` … Then stop."
  The session request (branch `release-v1.0.0`) asks for the Gate-3 packet **and** the Day 10–11 work in one
  session: README, technical note, `docs/TKS_DEMO.md`, the `results/provenance.json` fix, a CI workflow, the
  version bump to 1.0.0 and ticket closure. It stops before merge to `master` and before tagging `v1.0.0`.
- **Decision.** Asked in-session. The owner (Varun Bajpai) chose "Proceed, log override": continue past the Gate-3
  stop in this session, record the override here and in `docs/RUNLOG.md`, and stop before merge/tag for owner
  sign-off.
- **What the override does not cover.** No locked or owner-maintained file is edited (`core/**`, `probes/**`,
  `container.py`, `pipelines.py`, `eval/LOCK.sha256`, `SPEC.md`, `CLAUDE.md`, `tests/synthetic_allowlist.txt`,
  `tests/test_no_synthetic.py`, `.claude/**`). No threshold, split, estimator or probe changes. Gate 3 and Gate 4
  still need owner sign-off, so SPEC §9 item 7 ("all Gate 1–4 tickets closed") cannot be met on this branch.

## Open items for the owner (found during the release audit, 2026-12-19)

1. **`lee2019_mi/psd-lr` P5 SKIPPED** with "estimator raised ValueError on pre-cue windows: non-positive PSD value;
   refusing to clip (SPEC §3.5)" (`results/demo/lee2019_mi/psd-lr/nullcheck-report.json`,
   `probes.P5.verdict.reason`). Lee with psd-lr had never been run before Day 8: Gate 2 ran Lee s1 with ts-lr
   only (`results/gate2/lee2019_mi_s1_ts-lr.json`). This is the locked behaviour (SPEC §2.1: a P5 fit that raises means SKIPPED, with the
   exception text). Which subject, epoch or channel has a zero PSD bin has **not** been diagnosed. Documented as a
   limitation (`docs/LIMITATIONS.md`), not fixed.
2. **D-B summary RED** (both estimators) comes from P1 alone: the naive split shares 18 sessions while the auto
   claim is cross-session. This is structural and has no fit. It was already in `docs/GATE_2_PACKET.md` and RUNLOG
   (Day 7 examples), so it is treated as cleared and not as a new surprising result (CLAUDE.md §6).
3. **`docs/ORACLE_CHANGELOG.md`** still reads "(oracle not yet locked; Gate 1 pending)", but `eval/LOCK.sha256` is
   at gate 2. Owner-maintained: not edited.
4. **`docs/THRESHOLDS.md`** sign-off line is blank ("The owner signs off here at Gate 1: ____").
5. **D-C transfer route.** RUNLOG 2026-12-19 notes that the s02–s10 bytes came from a NEMAR nm000338 mirror
   (content = the GigaDB upload). `docs/DATA_LICENSES.md` and SPEC §6 still say "no file comes from NEMAR". Owner's
   call; not edited.

## 2026-12-20 — NC-V2-001 Module C census requested before the V2 pre-registration sign-off (RESOLVED 2026-12-20)

- **Request.** Run Module C (`scripts/shortcut_census.py`) on the 15 frozen-embedding npz files in
  `~/data/nullcheck-fm/embeddings/` with the pre-registered settings, and summarise the outputs.
- **Why it stops here.**
  1. `docs/V2_FM_PLAN.md` §9 puts step 4, the V2 pre-registration packet (§5.6) with owner sign-off, before step 5,
     the census. §5.6 covers the roster, layer and pooling per model, Tier-1 datasets with the §2.5 P7
     expectations, and directionless exploratory hypotheses (e.g. FH1), and says "before any FM score exists".
     `docs/FM_EXTRACTION.md` §6: "Scores come only from audits run after the V2 pre-registration sign-off (plan
     §5.6)". No V2 packet exists in `docs/`, and no sign-off appears in RUNLOG, TICKETS or this file.
  2. `scripts/shortcut_census.py` does not exist. Module C (§5.3–§5.5: matrix, `plan.json`, resumable units,
     `census.lock`, `census.json/.md/.svg`, live P7 once per card) is not yet implemented.
- **State.** No FM score has been computed. `verify()` accepted the 15 npz files (RUNLOG 2026-12-20).
- **Owner decision needed.** Sign off a V2 pre-registration packet (to be drafted as `docs/V2_PREREG_PACKET.md`
  from §5.2, `models.yaml` and §2.5), including the exploratory hypotheses. Then Module C can be built as its own
  step, with tests, and run.
- **Resolved 2026-12-20.** The owner signed `docs/V2_PREREG_PACKET.md` (SHA-256
  `1388c0cf74958a72775aa01592c29a8b556e64bc6fbd57fc8d5463c3afa50ac6`; RUNLOG 2026-12-20). The sign-off blocker is
  cleared. `scripts/shortcut_census.py` is still to be written (plan §9 step 5), which is work to do, not a blocker.

## 2026-12-21 — NC-V2-001 census stopped: Rule 6 classical consistency failure (bnci2014_001/ts-lr)

- **First differing path:** `provenance.manifest` (exact): census `'/Users/macvxace/eeg-nullcheck/data/MANIFEST.sha256'`, v1.0 `'data/MANIFEST.sha256'`.
- 1 difference(s) in 3049 compared values; the first 50 are in `units/bnci2014_001/ts-lr/unit.json`.
- Census report SHA-256 `ff214d214b08f3012081e9ad290f80d87619bc12e80e54b179b1dd6117a75537`; v1.0 `results/demo/bnci2014_001/ts-lr/nullcheck-report.json` SHA-256 `1a91e1fa4d3be129f0961a8e99bd33ac1403f40d110094adbeaaa9c539257753`.
- Presumed NullCheck bug (packet §6 rule 6). No tolerance is widened. The census stopped; this unit has no done.json.
- **Resolved 2026-12-21 (NullCheck bug, census wiring only).** The census build hook was
  `scripts/export_fm_container.build`, which passes `build_moabb` the absolute `REPO/data/MANIFEST.sha256`.
  v1.0 `cli.execute` passes the relative `data/MANIFEST.sha256`. The census now uses `census_build`
  (`scripts/shortcut_census.py`), which passes the manifest as `cli.execute` does. It verifies the same file, so the
  container is the same. The export default is unchanged, because the pinned `export.json` files record the absolute
  path. Rule 6, the packet, the manifest and every pinned hash are unchanged, and the plan is byte-identical
  (`b6b5fc59…`). All 8 ds004504 units are still complete. Regression test:
  `tests/unit/test_census.py::test_census_build_records_the_v1_manifest_path`. The owner re-runs the live census
  from the repo root (RUNLOG 2026-12-21).
<!-- census-rule6:c640fe0268dd17255eaaadfd10771bdc80920d72ca8b04820bf7a16c22fb2e9e:ff214d214b08f3012081e9ad290f80d87619bc12e80e54b179b1dd6117a75537 -->

## 2026-12-24 — NC-V3-001 conflicts with CLAUDE.md §9 (RESOLVED 2026-12-24)

- **Conflict.** CLAUDE.md §9 allows network access only for the listed scripts and the P7 model-card reads. The owner approved,
  in session on 2026-12-24, read-only GitHub access and read-only Hugging Face dataset metadata (`.tsv`/`.json` only).
- **What was done under that approval.** GET requests only: four GitHub repositories and braindecode issues; metadata of
  `braindecode/*` datasets; arXiv 2609.34466. No `dataset.zarr/` file was fetched.
- **Owner action.** Apply this replacement in CLAUDE.md §9 so the file matches the decision. Claude Code does not edit it.

```diff
-- Network access, except `scripts/download.py`, `scripts/day1_verify.py`, `openneuro-py`, package installation, and (on branch `v2-fm-shortcut-tax` under ticket `NC-V2-001`) read-only HTTPS GET fetches of `https://huggingface.co/braindecode/*/raw/main/README.md` and Hugging Face Hub read-only model-card metadata API endpoints for Probe P7 verification.
+- Network access, except `scripts/download.py`, `scripts/day1_verify.py`, `openneuro-py`, package installation, (on branch `v2-fm-shortcut-tax` under ticket `NC-V2-001`) read-only HTTPS GET fetches of `https://huggingface.co/braindecode/*/raw/main/README.md` and Hugging Face Hub read-only model-card metadata API endpoints for Probe P7 verification, and (on branch `v3-product-pivot` under ticket `NC-V3-001`) read-only GitHub access and read-only fetches of `.tsv`, `.json` and `README.md` files from Hugging Face datasets, never `dataset.zarr/`.
```

- **Resolved 2026-12-24.** The owner applied and committed the replacement line above in CLAUDE.md §9.

## 2026-12-24 — NC-V3-001 M3 waits for an owner edit of CLAUDE.md §1 and the allowlist (RESOLVED 2026-12-24)

- **Why.** `reliance.py` will give a real test window one component (a band or a channel group) of another real window of the
  same run. That is recombined real EEG. CLAUDE.md §1 does not mention it, and the allowlist entry for
  `permute_labels_within_run` was approved for labels, not row indices.
- **What the diff does.** It allows exactly that in one file and forbids saving swapped windows, fitting on them or calling them
  recordings. The allowlist change is a comment: M3 adds no RNG call site, so the gate itself needs no new entry.
- **Checked.** `git apply --check` passes on the repo, and `tests/test_no_synthetic.py` passes on a copy with the diff applied.
- **Owner action.** Review, then `git apply logs/m3_owner.diff` (same text as below) and commit. M3 does not start before that.

```diff
diff --git a/CLAUDE.md b/CLAUDE.md
index 574f3dc..e1a40d1 100644
--- a/CLAUDE.md
+++ b/CLAUDE.md
@@ -17,6 +17,7 @@ NullCheck audits other people's decoding results for shortcuts. It must hold its
   - **R3:** an identifier containing `synthetic`, `simulat`, `dummy`, `fake` or `mock`;
   - **R4:** importing `unittest.mock` / `mock`;
   - **R5:** a continuous-data processing call (`.filter`, `.notch_filter`, `.resample`, `.apply_hilbert`, `filter_data`) not in the allowlist. NullCheck processes epoch-local samples only (SPEC §2.3, §3.3).
+- **Component swaps (ticket `NC-V3-001`, M3).** Only `src/eeg_nullcheck/reliance.py` may recombine real windows: it may replace one component (a frequency band or a channel group) of a real test window with the same component of another real test window of the same run. The donor order comes only from `core/stats.py::permute_labels_within_run` applied to row indices. Swapped windows are only passed to the user's `predict`: never saved, never used for fitting, and never described as recordings.
 - **The allowlist is owner-maintained.** The Gate-1 proposed entries (commented until the owner approves) are `core/stats.py::permute_labels_by_subject::permutation`, `core/stats.py::permute_labels_within_run::permutation` and `core/stats.py::subject_bootstrap::integers`. If your code needs a new RNG draw or an exception to R5, **do not edit the allowlist**. Write the exact `path::qualname::method` triple in `BLOCKED.md` and stop.
 
 ## 2. The oracle is locked
diff --git a/tests/synthetic_allowlist.txt b/tests/synthetic_allowlist.txt
index 3dccec5..3ca0af6 100644
--- a/tests/synthetic_allowlist.txt
+++ b/tests/synthetic_allowlist.txt
@@ -3,5 +3,7 @@
 # PROPOSED at Gate 1 (Day 2). Read each call site in src/eeg_nullcheck/core/stats.py, then
 # uncomment. Until then tests/test_no_synthetic.py fails with exactly these three R2 findings.
 src/eeg_nullcheck/core/stats.py::permute_labels_by_subject::permutation
+# Owner-approved for NC-V3-001 M3: the next call site may also be given row indices, so that src/eeg_nullcheck/reliance.py
+# can pair each test window with a real donor window of the same run. No new call site is approved.
 src/eeg_nullcheck/core/stats.py::permute_labels_within_run::permutation
 src/eeg_nullcheck/core/stats.py::subject_bootstrap::integers
```

- **Resolved 2026-12-24.** The owner applied and committed the diff in `79fc431`.

## 2026-12-24 — NC-V3-001 M4: surprising result, position floor above chance on BNCI2014_001 (cleared; not blocking)

- **What.** In `examples/braindecode_audit.py` the position floor (F2) is well above 0.25 on four-class motor imagery with a
  cross-subject split. CLAUDE.md §6 presumes a NullCheck bug.
- **Check (scratch, labels and trial times only).** Not a bug. Trials start at the same samples in every subject, and the cue
  order is shared: in session `1test` eight of nine subjects (all but 4) have identical cue order in all six runs; in `0train`
  subjects 2, 3, 5, 7 and 8 share one order, and 6 and 9 another. The `events.tsv` files of `braindecode/bcic2a` on the Hub, at
  the revision OpenEEGBench pins, agree on every trial. The EEG of the subjects compared (1, 2, 3) is not duplicated.
- **Meaning.** Holding out subjects does not hold out the cue order here, so trial time predicts some labels of a new subject. It
  does not show that any EEG model uses this; a single-window model is not given the trial time.
- **For M5.** This was seen before `docs/V3_PREREG.md` exists. If M5 reports it, the pre-registration must list it as already
  known, not as a prediction, and the numbers must come from a committed script.

## 2026-12-24 — NC-V3-001 M5: Stage A stopped by a registered stop rule on `faced` (resolved)

- **What.** The registered run (`scripts/v3_proof.py stage-a results/v3/stage_a.json` at commit `087a227`) stopped in its input
  checks with `[NC-E019] faced: 8 classes in the files, 9 configured`. No floor was computed for any dataset and no result file was
  written. `docs/V3_PREREG.md` §7 says to stop when a class is absent from the test rows of a §3 dataset.
- **Cause: the hosted data, not the reader.** Read as raw text, the 123 `events.tsv` files of `braindecode/faced` at the pinned
  revision hold the labels 0, 1, 2, 3, 5, 6, 7 and 8 in 19217 rows. No row has label 4 and none is empty. `open-eeg-bench` 0.6.0
  configures `n_classes=9`. Why label 4 is absent is not known; the dataset's README does not say.
- **Seen while diagnosing:** the total number of windows per label over all `faced` files. No label-by-time table, no order of labels,
  no count by subject or by split. P3 is still blind to its result.
- **State of the other inputs.** `arithmetic_zyma2019`, `bcic2a`, `bcic2020_3`, `physionet` and `chbmit` passed the input checks.
  `isruc_sleep` and `mdd_mumtaz2016` come after `faced` and were not reached. The reliance runs were not started.
- **Why it needs a decision.** §3 defines chance as 1/K with K "the number of classes", and here the two readings differ. Balanced
  accuracy averages over the classes that occur, so with eight a constant guess scores 1/8, not 1/9. With K = 9 every constant guess
  on `faced` would look 0.014 above chance and fire the group-floor stop rule.
- **Options.**
  1. *Proposed.* K is the number of distinct labels in the pinned files: 8 for `faced`, as configured elsewhere unless the files
     differ. The prediction, the 0.02 margin and the interval rule stay. The bar for the `faced` floor rises from 0.131 to 0.145.
     The mismatch is reported as a fact, and the stop rule still fires if one of the K labels is absent from the test rows.
  2. Drop P3 as not scorable, and print the `faced` floors as description only.
- **To go on:** the owner's choice as a dated addendum to `docs/V3_PREREG.md`, the matching change in `check_input`, one new
  registered run. This stopped attempt stays logged.
- **Resolved 2026-12-24.** The owner approved option 1: `docs/V3_PREREG.md`, Addendum 1.

## 2026-12-24 — NC-V3-001 M5: surprising Stage A results, checked (no bug found; not blocking)

Checked with scratch code after the registered run; exploratory, not pre-registered. The results stand as in `results/v3/stage_a.json`.

- **`bcic2020_3`: the position floor is exactly 0.2 with a zero-width interval.** The rule gives every test window the same label. Each
  test recording covers only the first 152 s after its first window, each training recording 929 s, and the tree's first leaf covers
  0 to 542 s. So the registered position floor could not find anything within the test period. A tree fitted on the training trials
  of that period alone reaches 0.208, also not at least 0.02 above chance. V1 is scored wrong as registered.
- **`arithmetic_zyma2019`: the position floor is 0.833 for each of the four test subjects.** Every recording has one label. Mental
  arithmetic recordings have 12 windows; rest recordings have 36 in the test set. Any window after the length of an arithmetic
  recording must be rest. (Corrected 2026-12-24: this entry first had the two tasks swapped.) So the length of a recording gives the label away. Seen for the first time in this run, no prediction was made, and
  with four subjects there is no interval.
- **`faced` and `mdd_mumtaz2016`: the interval is above chance, but the floor is less than 0.02 above it.** P3 and P4 count as right
  because of the registered margin, not because the floor equals chance.
- **Package version 2.0.1 in the provenance.** The install metadata of `.venv-torch` is stale. The code that ran is this repository at
  the recorded commit (`eeg_nullcheck.__version__` 3.0.0.dev0).
