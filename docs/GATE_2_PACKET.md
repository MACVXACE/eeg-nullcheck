# Gate 2 packet — Probes, engine, sanity gates

- Generated 2026-12-17T22:26:12 on macOS-26.5.1-arm64-arm-64bit-Mach-O, Python 3.15.2, git `fd9a2be`, n_jobs=4

## Automated checks

| Check | Result |
|---|---|
| unit tests | PASS |
| real-data tests | PASS |
| AST no-synthetic gate (R1-R5) | PASS |
| oracle lock | PASS |
| ruff | PASS |
| mypy (strict) | PASS |

## Sanity gates (SPEC §7)

| Gate test | Result |
|---|---|
| test_s1_naive_shares_subjects_in_every_fold_honest_in_none | PASS |
| test_s2_lookup_na_under_honest_split | PASS |
| test_s3_p4_skipped_static_label | PASS |
| test_s4_p5_index_guard | PASS |
| test_s5_bnci_naive_headline_above_chance | PASS |
| test_s6_aux_channels | PASS |

## Locked audits (default oracle; no deviations)

### D-B BNCI2014_001 (9 subjects), ts-lr — 208 s

- Headline (Naive shuffled 5-fold (common practice)): **0.691** [0.576, 0.938], chance 0.500
- Honest (cross-session (9 folds)): **0.694**; gap -0.3 pp [-1.7, 6.9]
- Summary: **RED**; not scored: ['P3']; deviations: []

| Probe | State | Reason | Conv. warnings | Runtime (s) |
|---|---|---|---|---|
| P1 | RED | 18 session(s) appear in both train and test | 0 | 0.0 |
| P2 | GREEN | gap -0.3 pp (CI low -1.7 pp) | 0 | 3.1 |
| P3 | N/A | labels vary within subject | 0 | 0.0 |
| P4 | GREEN | trial position: 0.528 (p=0.0649) | 0 | 37.6 |
| P5 | GREEN | pre-cue EEG 0.486 (p=0.7114) | 0 | 32.6 |
| P6 | AMBER | eog alone beats chance: 0.528 (p=0.0050) | 0 | 126.7 |

### D-B BNCI2014_001 (9 subjects), psd-lr — 288 s

- Headline (Naive shuffled 5-fold (common practice)): **0.590** [0.542, 0.781], chance 0.500
- Honest (cross-session (9 folds)): **0.556**; gap 3.5 pp [-3.8, 8.7]
- Summary: **RED**; not scored: ['P3']; deviations: []

| Probe | State | Reason | Conv. warnings | Runtime (s) |
|---|---|---|---|---|
| P1 | RED | 18 session(s) appear in both train and test | 0 | 0.0 |
| P2 | GREEN | gap 3.5 pp (CI low -3.8 pp) | 0 | 2.3 |
| P3 | N/A | labels vary within subject | 0 | 0.0 |
| P4 | GREEN | trial position: 0.528 (p=0.0649) | 0 | 32.2 |
| P5 | GREEN | pre-cue EEG 0.497 (p=0.4627) | 0 | 47.7 |
| P6 | AMBER | eog alone beats chance: 0.528 (p=0.0050) | 0 | 204.2 |

### D-C Lee2019_MI subject 1 only (exploratory; NOT the D-C demo), ts-lr

- Headline (Naive shuffled 5-fold (common practice)): **0.720** [0.720, 0.720], chance 0.500
- Honest (cross-session (1 folds)): **0.735**; gap -1.5 pp [-1.5, -1.5]
- Summary: **RED**; not scored: ['P3']; deviations: []

| Probe | State | Reason | Conv. warnings | Runtime (s) |
|---|---|---|---|---|
| P1 | RED | 2 session(s) appear in both train and test | 0 | 0.0 |
| P2 | GREEN | gap -1.5 pp (CI low -1.5 pp) | 0 | 1.8 |
| P3 | N/A | labels vary within subject | 0 | 0.0 |
| P4 | GREEN | trial position: 0.537 (p=0.0759) | 0 | 1.2 |
| P5 | GREEN | pre-cue EEG 0.448 (p=0.9453) | 0 | 19.0 |
| P6 | GREEN | emg alone 0.483 (p=0.6816) | 0 | 72.5 |

## D-A (ds004504) cost projection — no D-A audit was run

```json
{
  "build_s": 106.23429041599593,
  "n_epochs": 26888,
  "n_jobs": 4,
  "n_perm": 200,
  "ts-lr": {
    "prep_l1_l2_s": 105.71690029100137,
    "tail_fit_1fold_s": 0.319090832999791,
    "identity_fit_1fold_s": 2.756339792002109,
    "p6_prep_s": 15.118079209001735,
    "p6_tail_fit_1fold_s": 41.0469563749939,
    "p6_perm_batch_size": 4,
    "p6_perm_batch_wall_s": 568.2267491250022,
    "p6_perm_amortized_s": 142.05668728125056,
    "projected_total_min": 480.8637950971681
  },
  "psd-lr": {
    "prep_l1_l2_s": 29.706182041998545,
    "tail_fit_1fold_s": 5.863102750001417,
    "identity_fit_1fold_s": 58.616396541998256,
    "p6_prep_s": 11.023235916996782,
    "p6_tail_fit_1fold_s": 26.61625295900012,
    "p6_perm_batch_size": 4,
    "p6_perm_batch_wall_s": 529.2783225410021,
    "p6_perm_amortized_s": 132.31958063525053,
    "projected_total_min": 447.3882802071685
  },
  "peak_rss_main_process_gb": 2.91282944
}
```

## Command output

### unit tests

```
.....................................................                    [100%]
53 passed in 2.56s
```

### real-data tests

```
...............................                                          [100%]
=============================== warnings summary ===============================
tests/realdata/test_audit_real.py: 18 warnings
tests/realdata/test_determinism_build.py: 18 warnings
tests/realdata/test_engine_equivalence.py: 160 warnings
  /Users/macvxace/eeg-nullcheck/.venv/lib/python3.15/site-packages/moabb/datasets/bnci/base.py:456: FutureWarning: Montage name 'standard_1005' is deprecated and will be removed in MNE 1.14. Use 'colin27_1005' instead.
    montage = make_standard_montage("standard_1005")

tests/realdata/test_container_real.py::test_lee_s1
tests/realdata/test_container_real.py::test_lee_s1
tests/realdata/test_container_real.py::test_lee_s1
tests/realdata/test_container_real.py::test_lee_s1
  /Users/macvxace/eeg-nullcheck/.venv/lib/python3.15/site-packages/moabb/datasets/Lee2019.py:168: FutureWarning: Montage name 'standard_1005' is deprecated and will be removed in MNE 1.14. Use 'colin27_1005' instead.
    montage = make_standard_montage("standard_1005")

tests/realdata/test_engine_equivalence.py: 36 warnings
  /Users/macvxace/eeg-nullcheck/.venv/lib/python3.15/site-packages/sklearn/linear_model/_logistic.py:1556: FutureWarning: 'C' was deprecated in version 1.10 and will be removed in 1.14. Use alpha instead. Note that setting the new parameter alpha=1/C gives the same results as the old C. You can avoid this warning by setting alpha and leaving C to its default.
    warnings.warn(depr_msg, FutureWarning)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
31 passed, 236 warnings in 345.46s (0:05:45)
```

### AST no-synthetic gate (R1-R5)

```
.                                                                        [100%]
1 passed in 0.07s
```

### oracle lock

```
.                                                                        [100%]
1 passed in 0.01s
```

### ruff

```
All checks passed!
```

### mypy (strict)

```
Success: no issues found in 28 source files
```

## Owner sign-off checklist

- [ ] Read `src/eeg_nullcheck/probes/**`, `container.py`, `pipelines.py`
- [ ] `python scripts/lock_oracle.py --gate 2`; re-run the oracle-lock test
- [ ] Add deny rules for `probes/**`, `container.py`, `pipelines.py`
