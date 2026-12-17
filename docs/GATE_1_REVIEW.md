# Gate 1 review (Dec 17 2026) — verdict: **PASS**, with non-blocking items

Packet reviewed: `docs/GATE_1_PACKET.md` (generated at `a1f51a2`; owner reports the final lock commit
`bf7c797` with a clean tree), plus `docs/gate1_timing.json`.

| ID | Finding | Severity | Action |
|---|---|---|---|
| G1-01 | All six checks PASS. Oracle locked. Allowlist approved. S4 (P5 guard) and S6 (EOG/EMG present) hold on real data: pre-valid fraction 1.0 for both D-B and D-C s1 | — | None |
| G1-02 | The packet was generated with uncommitted changes (`a1f51a2`); the lock commit is `bf7c797` | Minor | Re-run `scripts/gate1_packet.py` at `bf7c797` and commit it, so the record matches the locked tree |
| G1-03 | `summary()` emitted `std: NaN` for one-subject datasets, which is invalid strict JSON | Minor | Fixed in `container.py` (unlocked until Gate 2): min/mean/max only |
| G1-04 | ds004504 timings (66 s build, (26888, 19, 500), 2.04 GB, 73–91 s per fit) were measured by hand and are not in `gate1_timing.json`. The "12–15 min per estimator" estimate omits P3's 65-class identity model and P6's 200-permutation null, which dominate | Medium | Log the commands and numbers in RUNLOG. `scripts/gate2_packet.py` measures and projects all D-A cost components |
| G1-05 | **Provenance error.** moabb 1.7.2 downloads Lee2019 from GigaDB Wasabi S3 (`Lee2019_URL`); `nemar_id = "nm000338"` is metadata only. SPEC §6, `DATA_LICENSES.md` and the Day-1 RUNLOG say "served from NEMAR nm000338 v1.0.5" | Medium | Owner corrects SPEC §6 (ticket NC-34) and `DATA_LICENSES.md`. Demo config comment fixed |
| G1-06 | Lee s02–s10 are throttled. Any "alternate route" must deliver the **same GigaDB `.mat` files** at the paths `Lee2019_MI.data_path()` resolves to. A NEMAR/BIDS copy is a different format and will not load through the verified builder | Medium | Use resumable downloads of the same URLs (Gate-2 commands); the manifest records SHA-256 |
| G1-07 | D-C contingency is not pre-registered | Medium | Owner adds before any D-C run (NC-35): *"If by Day 8 (Dec 24) fewer than 10 of Lee subjects 1–10 load and pass the manifest check, D-C runs on exactly those that do, listed in RUNLOG before the run. H5 stays exploratory and the report states the deviation."* |

## Gate 2 tickets (implemented in this drop unless marked)

| ID | Change |
|---|---|
| NC-25 | Owner suggestion accepted. Stateless per-epoch steps (`EpochBandpass`, `LogPSD`, `Covariances`, matched by **exact type**) are computed once for all epochs before any split. They are memory- and disk-cached (`results/cache/l1_<sha256>.npy`, keyed by array content + step params + package version). Unsupervised fitted steps (`TangentSpace`, `StandardScaler`, exact type) are fitted per fold on training rows only and reused across permutations. Supervised tails are refit every time. Tested on real data: cached predictions equal plain `clone(est).fit().predict()` |
| NC-26 | `n_jobs`: permutations, P3 identity folds and P4 nulls run in parallel. Per-permutation seeds come from `core.stats.make_rng(seed, probe, "perm", k)`, so results are identical for any `n_jobs` (tested) |
| NC-27 | P3 returns N/A without fitting an identity model when `seen_fraction == 0` (S2) |
| NC-28 | `audit()` = `build_context()` + `compute_headline()` + probes. The headline is fitted only if P2/P3/P5/P6 are requested |
| NC-29 | User `cv` semantics. A splitter gets `groups=subject` for pooled fits, or `groups=run_key` within each subject for per-subject fits. A fold list is taken as-is, with an overlap/range check |
| NC-30 | **SPEC amendment for owner:** `audit()` gains `n_jobs`, `cache_dir`, `record_fits` (additive; no effect on results) |
| NC-31 | Limitation, documented: permutation-null fits run in worker processes and are not individually logged. They reuse the logged folds' index arrays, so train/test disjointness holds by construction |
| NC-32 | P6 stores each family's null in `metrics.families.<name>.null`; P4 stores the lag-1 null in `metrics.lag1_null` |
| NC-33 | Every probe is built only on locked `core` functions. No new RNG call sites: AST gate passes with no allowlist change. Oracle lock re-verified: `core/**` untouched |
| NC-34 | Owner: correct the Lee2019 source in SPEC §6 / DATA_LICENSES (G1-05) |
| NC-35 | Owner: pre-register the D-C contingency (G1-07) |
