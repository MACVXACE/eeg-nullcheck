# Gate 1 packet — Data & Oracle Lock

- Generated: 2026-12-17T18:44:20 on macOS-26.5.1-arm64-arm-64bit-Mach-O, Python 3.15.2
- Git: `a1f51a2` (uncommitted changes present)

## Automated checks

| Check | Result |
|---|---|
| unit tests | PASS |
| real-data tests | PASS |
| AST no-synthetic gate (R1-R5) | PASS |
| oracle lock | PASS |
| ruff | PASS |
| mypy (strict) | PASS |

## Timing and dataset summaries (docs/gate1_timing.json)

```json
{
  "builds": {
    "bnci_build_s_9subj": "22.4 s",
    "lee_build_s_1subj": "72.4 s"
  },
  "projections": {
    "bnci_projected_s": "3.4 min",
    "lee_projected_s_10subj": "21.9 min"
  }
}
```

<details><summary>Full timing JSON</summary>

```json
{
  "machine": "macOS-26.5.1-arm64-arm-64bit-Mach-O",
  "python": "3.15.2",
  "bnci_build_s_9subj": 22.413410249999288,
  "bnci_summary": {
    "n_epochs": 2592,
    "n_subjects": 9,
    "n_eeg": 22,
    "n_task_samples": 500,
    "n_pre_samples": 325,
    "pre_valid_fraction": 1.0,
    "aux": {
      "eog": [
        "EOG1",
        "EOG2",
        "EOG3"
      ]
    },
    "line_freq": 50.0,
    "label_scope": "trial",
    "class_counts": {
      "left_hand": 1296,
      "right_hand": 1296
    },
    "sessions_per_subject": {
      "count": 9.0,
      "mean": 2.0,
      "std": 0.0,
      "min": 2.0,
      "25%": 2.0,
      "50%": 2.0,
      "75%": 2.0,
      "max": 2.0
    }
  },
  "bnci_s1_cross_session": {
    "ts-lr": {
      "t_full_fit_s": 0.38835020899932715,
      "t_lr_refit_s": 0.0031283749995054677,
      "n_train": 144,
      "n_features": 253
    },
    "psd-lr": {
      "t_full_fit_s": 0.1597081670006446,
      "t_lr_refit_s": 0.0067248329978610855,
      "n_train": 144,
      "n_features": 880
    }
  },
  "bnci_projected_s": 202.02277467804015,
  "lee_build_s_1subj": 72.38740266699824,
  "lee_summary": {
    "n_epochs": 400,
    "n_subjects": 1,
    "n_eeg": 62,
    "n_task_samples": 500,
    "n_pre_samples": 325,
    "pre_valid_fraction": 1.0,
    "aux": {
      "emg": [
        "EMG1",
        "EMG2",
        "EMG3",
        "EMG4"
      ]
    },
    "line_freq": 60.0,
    "label_scope": "trial",
    "class_counts": {
      "left_hand": 200,
      "right_hand": 200
    },
    "sessions_per_subject": {
      "count": 1.0,
      "mean": 2.0,
      "std": NaN,
      "min": 2.0,
      "25%": 2.0,
      "50%": 2.0,
      "75%": 2.0,
      "max": 2.0
    }
  },
  "lee_s1_cross_session": {
    "ts-lr": {
      "t_full_fit_s": 2.1529813330016623,
      "t_lr_refit_s": 0.006846290998510085,
      "n_train": 200,
      "n_features": 1953
    },
    "psd-lr": {
      "t_full_fit_s": 0.7333197080006357,
      "t_lr_refit_s": 0.01411533400096232,
      "n_train": 200,
      "n_features": 2480
    }
  },
  "lee_projected_s_10subj": 1312.4161314375779
}
```
</details>

## Command output

### unit tests

`-m pytest -q tests/unit`

```
..............................................                           [100%]
46 passed in 2.16s
```

### real-data tests

`-m pytest -q tests/realdata`

```
..................                                                       [100%]
=============================== warnings summary ===============================
tests/realdata/test_container_real.py: 18 warnings
tests/realdata/test_determinism_build.py: 18 warnings
  /Users/macvxace/eeg-nullcheck/.venv/lib/python3.15/site-packages/moabb/datasets/bnci/base.py:456: FutureWarning: Montage name 'standard_1005' is deprecated and will be removed in MNE 1.14. Use 'colin27_1005' instead.
    montage = make_standard_montage("standard_1005")

tests/realdata/test_container_real.py::test_lee_s1
tests/realdata/test_container_real.py::test_lee_s1
tests/realdata/test_container_real.py::test_lee_s1
tests/realdata/test_container_real.py::test_lee_s1
  /Users/macvxace/eeg-nullcheck/.venv/lib/python3.15/site-packages/moabb/datasets/Lee2019.py:168: FutureWarning: Montage name 'standard_1005' is deprecated and will be removed in MNE 1.14. Use 'colin27_1005' instead.
    montage = make_standard_montage("standard_1005")

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
18 passed, 40 warnings in 87.05s (0:01:27)
```

### AST no-synthetic gate (R1-R5)

`-m pytest -q tests/test_no_synthetic.py`

```
.                                                                        [100%]
1 passed in 0.05s
```

### oracle lock

`-m pytest -q tests/test_oracle_lock.py`

```
.                                                                        [100%]
1 passed in 0.01s
```

### ruff

`ruff check src tests scripts`

```
All checks passed!
```

### mypy (strict)

`-m mypy`

```
Success: no issues found in 14 source files
```

## Owner sign-off checklist

- [ ] Read `src/eeg_nullcheck/core/{splits,stats,verdicts}.py` and `core/locked.yaml`
- [ ] Read the three RNG call sites in `core/stats.py`; uncomment them in `tests/synthetic_allowlist.txt`
- [ ] `python scripts/lock_oracle.py --gate 1`, then re-run this packet (oracle lock must PASS)
- [ ] Thresholds justified in `docs/THRESHOLDS.md`
- [ ] Enable `.claude/settings.json` deny rules incl. `core/**`
