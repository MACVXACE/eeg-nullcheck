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
