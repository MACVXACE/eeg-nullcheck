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
