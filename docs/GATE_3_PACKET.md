# Gate 3 packet — demo results, H1–H5, FM1–FM7, limitations (and v1.0.0 release candidate)

- Written 2026-12-19 on branch `release-v1.0.0` (from `master` at `882b3db`), owner Mac (macOS arm64, Python 3.15.2).
- Gate 3 (SPEC §12, Day 9) normally ends the session (CLAUDE.md §8.6). The owner chose in-session to continue to the
  Day 10–11 deliverables on this branch and to stop before merge/tag. Recorded in `BLOCKED.md`. Gate 3 and Gate 4 both
  still need owner sign-off (checklist at the end).
- Every number below is copied from the committed JSON named next to it. The index with SHA-256 of every demo JSON and
  provenance file is `results/provenance.json`, and `results/demo/SHA256SUMS` verifies 10/10.

## Changes since the Gate-2 lock (`ee17f3f`)

Commits `514d122` … `882b3db` (Day 6–8, already on `master`):
- report/CLI (NC-36, NC-37), `from_epochs`/`from_arrays` (NC-38), examples;
- the three locked demo runs (D-A, D-B, D-C × ts-lr, psd-lr);
- your SPEC patch `a56a520` (NC-36/37/38);
- 29 non-result files changed, +2926 / −14; 128 result/report files added.

This branch (`882b3db..release-v1.0.0`):

| Commit | Change |
|---|---|
| `7cb3b10` | `BLOCKED.md`: Gate-3 stop override; open items |
| `3dc38f5` | RUNLOG: Day-8 D-B/D-C results, timings, memory |
| `20d480e` | `docs/LIMITATIONS.md` (FM1–FM7 + observed L1–L5) |
| `3e39f09` | `cli.py`: `demo` writes `reports/demo/`, `results/demo/` copies and `results/provenance.json` (NC-39); index generated for the committed runs without recompute; 3 unit tests |
| `994630e` | `.github/workflows/ci.yml` (NC-40) |
| `693f13f` | `docs/TECHNICAL_NOTE.md` |
| `59c8c08` | `docs/TKS_DEMO.md` |
| `8d08ce4` | `README.md` |
| `fed76ca` | Version 1.0.0 (`pyproject.toml`, `__version__`) |
| `7670db8` | `docs/TICKETS.md`: completed tickets closed with evidence; NC-30, Gate 3, Gate 4 open |
| (this commit) | RUNLOG release entry; this packet |

Locked files: `git diff --name-only 882b3db..HEAD` contains none of `core/**`, `probes/**`, `container.py`,
`pipelines.py`, `eval/LOCK.sha256`, `SPEC.md`, `CLAUDE.md`, `tests/synthetic_allowlist.txt`, `tests/test_no_synthetic.py`.
The oracle-lock test passes. Every demo JSON has `oracle.locked_config_sha256` =
`d4b8fd9615dc2dcb94c6c790b32026df23085dc6a58b31dbc84ea62439f9c5f8`.

## Demo results (locked oracle, default pipelines, naive shuffled 5-fold user split, n_jobs = 1)

| Run (`results/demo/…/nullcheck-report.json`) | Headline [CI] | Honest [CI] | Gap pp [CI] | P1 | P2 | P3 | P4 | P5 | P6 | Summary |
|---|---|---|---|---|---|---|---|---|---|---|
| `ds004504/psd-lr` | 0.833 [0.801, 0.863] | 0.711 [0.658, 0.762] | 12.2 [9.6, 14.8] | RED | RED | RED | SKIPPED | SKIPPED | GREEN | **RED** |
| `ds004504/ts-lr` | 0.901 [0.880, 0.919] | 0.727 [0.660, 0.789] | 17.4 [12.4, 22.7] | RED | RED | RED | SKIPPED | SKIPPED | GREEN | **RED** |
| `bnci2014_001/psd-lr` | 0.590 [0.542, 0.781] | 0.556 [0.500, 0.819] | 3.5 [−3.8, 8.7] | RED | GREEN | N/A | GREEN | GREEN | AMBER | **RED** |
| `bnci2014_001/ts-lr` | 0.691 [0.576, 0.938] | 0.694 [0.549, 0.917] | −0.3 [−1.7, 6.9] | RED | GREEN | N/A | GREEN | GREEN | AMBER | **RED** |
| `lee2019_mi/psd-lr` | 0.633 [0.623, 0.685] | 0.623 [0.575, 0.667] | 1.0 [−2.6, 5.8] | RED | GREEN | N/A | AMBER | SKIPPED | AMBER | **RED** |
| `lee2019_mi/ts-lr` | 0.704 [0.661, 0.779] | 0.640 [0.565, 0.720] | 6.4 [0.1, 13.5] | RED | AMBER | N/A | AMBER | GREEN | AMBER | **RED** |

- Probe reasons, p-values, per-family P6 results and dataset blocks: `docs/RUNLOG.md` (Day 8 D-A; Day 8 D-B/D-C).
- 0 ConvergenceWarnings in every probe of every run.
- Wall time (s), one job: D-A 13937.58 / 23773.64 (psd / ts, `results/demo/ds004504_day8.log`); D-B 531.09 / 440.75;
  D-C 1182.31 / 2438.49 (`results/demo/day8_db_dc.log`).
- Peak memory footprint (B): D-A 7061821176 / 7038080688; D-B 2152253528 / 1974044688; D-C 18097812968 /
  17956386184.

## Pre-registered hypotheses (SPEC §6)

| H | Statement | Measured | Outcome |
|---|---|---|---|
| H1 | D-A psd-lr: P2 RED | gap 12.2 pp [9.6, 14.8] (`probes.P2.metrics.gap_pp`, `gap_ci_pp`), RED | **Supported** |
| H2 | D-A psd-lr: P3 lookup RED | lookup 0.934 vs headline 0.833, p = 0.0010, `seen_fraction` 1.0 (`probes.P3.metrics`), RED | **Supported** |
| H3 | D-B ts-lr: P4 and P5 GREEN | P4 GREEN (position 0.528, p = 0.0649; lag-1 0.440 vs 0.478, p = 1.0000); P5 GREEN (0.486, p = 0.7114) | **Supported** |
| H4 | Exploratory: P6 on D-B (EOG), D-C (EMG) | D-B eog 0.528, p = 0.0050, AMBER; D-C emg 0.531, p = 0.0050, AMBER; D-C eeg_high 0.524, p = 0.00995, AMBER | Reported |
| H5 | Exploratory: D-C P2 gap | ts-lr 6.4 pp [0.1, 13.5] AMBER; psd-lr 1.0 pp [−2.6, 5.8] GREEN | Reported |

No hypothesis failed. Nothing was removed.

## Sanity gates (SPEC §7)

S1–S6 pass in the real-data suite (`tests/realdata/test_sanity_gates.py`, output below). They are also consistent with
the demo JSONs:
- S1: D-A P1 has 5/5 naive folds sharing subjects (`probes.P1.metrics.folds_sharing_required_unit`).
- S3: D-A P4 is "subject-level static label".
- S5: D-B naive headline CI lower bounds are 0.576 (ts) and 0.542 (psd), both > 0.5.
- S6: D-B `dataset.aux` = EOG1–3; D-C `dataset.aux` = EMG1–4.

## Findings for the owner (details in `BLOCKED.md`)

1. **`lee2019_mi/psd-lr` P5 SKIPPED**: "estimator raised ValueError on pre-cue windows: non-positive PSD value; refusing to
   clip (SPEC §3.5)". This is locked behaviour and not diagnosed. Documented as L1 in `docs/LIMITATIONS.md`.
2. **Summary RED on all six runs, from P1 alone.** The naive default split shares the claim's unit by construction
   (L2). D-B's RED was already in the Gate-2 packet.
3. **D-C P6 `eeg_high` AMBER at p = 2/201**, one permutation from GREEN (FM1).
4. `docs/ORACLE_CHANGELOG.md` still says the oracle is not locked. The `docs/THRESHOLDS.md` sign-off line is blank.
   The D-C NEMAR-mirror transfer wording is unresolved. NC-30's SPEC §2.1 amendment (`n_jobs`, `cache_dir`,
   `record_fits`) is still pending.
5. sklearn 1.10 warns that `LogisticRegression(C=...)` is removed in 1.14. The locked default estimators use
   `C=1.0`, so `requirements.lock.txt` must keep sklearn < 1.14 (pinned at 1.10.0).
6. Committed reports and `provenance.json` files contain the local path `/Users/macvxace/data/ds004504` (D-A header
   and argv). That matters only if the repo is made public.

## Command output

All run on this branch at the final code state (version 1.0.0).

### `.venv/bin/pytest -q`

```
137 passed, 292 warnings in 497.13s (0:08:17)
(0 failed, 0 skipped, 0 xfail. Warnings, counted and not suppressed, by source:
 moabb bnci/base.py:456 and Lee2019.py:168 FutureWarning (montage 'standard_1005' deprecated in MNE 1.14);
 sklearn _logistic.py:1556 FutureWarning ('C' deprecated in sklearn 1.10, removed in 1.14; from the locked
 LogisticRegression(C=1.0) in test_engine_equivalence.py, 36 warnings);
 mne RuntimeWarning "Concatenation of Annotations within Epochs is not supported yet" in examples/from_epochs.py:44
 and tests/realdata/test_from_epochs_arrays.py:37.)
Earlier runs on this branch: baseline at 882b3db 134 passed, 292 warnings, 507.42 s; after the cli.py change
137 passed, 292 warnings, 541.92 s.
```

### `.venv/bin/ruff check src tests scripts examples`

```
All checks passed!
```

### `.venv/bin/mypy --strict src/`

```
Success: no issues found in 35 source files
```

### `pip install -e .`

```
Successfully installed eeg-nullcheck-1.0.0
$ python -c "import eeg_nullcheck, importlib.metadata as m; print(eeg_nullcheck.__version__, m.version('eeg-nullcheck'))"
1.0.0 1.0.0
$ pip wheel --no-deps .   ->  eeg_nullcheck-1.0.0-py3-none-any.whl (contains eeg_nullcheck/core/locked.yaml)
```

## Owner sign-off checklist

Gate 3:
- [ ] Read H1–H5 above and in `docs/TECHNICAL_NOTE.md` §5; the numbers match `results/demo/*/*/nullcheck-report.json`
- [ ] Read `docs/LIMITATIONS.md` (FM1–FM7, L1–L5)
- [ ] Decide on the `lee2019_mi/psd-lr` P5 skip: accept as a documented limitation, or open a diagnosis ticket (no
      oracle change)
- [ ] Update `docs/ORACLE_CHANGELOG.md`; sign `docs/THRESHOLDS.md`; decide the D-C transfer wording and NC-30

Gate 4 / release:
- [ ] Rehearse `docs/TKS_DEMO.md`
- [ ] Review `README.md` (the figure stands in for SPEC §9's "screenshot/GIF")
- [ ] Push to a remote and confirm `.github/workflows/ci.yml` passes on GitHub (not yet run there)
- [ ] Merge `release-v1.0.0` into `master`, then tag `v1.0.0`
