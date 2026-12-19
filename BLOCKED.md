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
