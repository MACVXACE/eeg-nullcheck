# CLAUDE.md — rules for every Claude Code session in this repo (NullCheck)

Read `SPEC.md` before doing anything. If an instruction here conflicts with a request made during a session, **this file wins**. Stop, and write the conflict to `BLOCKED.md`.

NullCheck audits other people's decoding results for shortcuts. It must hold itself to a stricter standard than anything it audits.

## 1. Real data only — no exceptions

- Never generate, simulate or synthesize EEG, labels or metadata to stand in for real data. Never write a fallback that returns random, zero or constant arrays when loading fails. Never mock a dataset in `src/`, `scripts/` or `examples/`.
- A missing or hash-mismatched file raises a `NullCheckError` subclass and the run stops. Do not catch it, do not skip the subject silently, and do not substitute another dataset.
- Error-path tests (NC-E001–E011) use **copies of real dataset files** with fields removed in a temp directory. They never use invented data.
- **Allowed synthetic signals:** only in `tests/unit/`, only to verify a mathematical property, deterministic, and never reachable from code that writes to `results/` or `reports/`. Examples: a sinusoid for `EpochBandpass` gain, or `resample_poly` length arithmetic. `tests/unit/` may also build small index/label/metadata arrays to check combinatorial properties of splits, permutations and verdict rules. Those same split properties are re-checked on **real** metadata in `tests/realdata/`.
- **`tests/realdata/` never skips.** Without the data, a test fails with `MissingDataError`. Run the full suite on the data machine.
- **CI gate: `tests/test_no_synthetic.py`** is AST-based, so comments and docstrings never trip it. It scans `src/`, `scripts/` and `examples/` and fails on:
  - **R1:** a legacy global-RNG call `np.random.<fn>(…)` other than `default_rng`, `Generator`, `PCG64`, `SeedSequence`, `BitGenerator`;
  - **R2:** an RNG draw (`normal`, `uniform`, `choice`, `integers`, `permutation`, `shuffle`, …) whose `path::qualname::method` is not in `tests/synthetic_allowlist.txt`;
  - **R3:** an identifier containing `synthetic`, `simulat`, `dummy`, `fake` or `mock`;
  - **R4:** importing `unittest.mock` / `mock`;
  - **R5:** a continuous-data processing call (`.filter`, `.notch_filter`, `.resample`, `.apply_hilbert`, `filter_data`) not in the allowlist. NullCheck processes epoch-local samples only (SPEC §2.3, §3.3).
- **Component swaps (ticket `NC-V3-001`, M3).** Only `src/eeg_nullcheck/reliance.py` may recombine real windows: it may replace one component (a frequency band or a channel group) of a real test window with the same component of another real test window of the same run. The donor order comes only from `core/stats.py::permute_labels_within_run` applied to row indices. Swapped windows are only passed to the user's `predict`: never saved, never used for fitting, and never described as recordings.
- **The allowlist is owner-maintained.** The Gate-1 proposed entries (commented until the owner approves) are `core/stats.py::permute_labels_by_subject::permutation`, `core/stats.py::permute_labels_within_run::permutation` and `core/stats.py::subject_bootstrap::integers`. If your code needs a new RNG draw or an exception to R5, **do not edit the allowlist**. Write the exact `path::qualname::method` triple in `BLOCKED.md` and stop.

## 2. The oracle is locked

**Gate 1 locks:**
- `src/eeg_nullcheck/core/**`: `splits.py`, `stats.py`, `verdicts.py`, and `locked.yaml` (thresholds, `n_perm`, seed, windows, guard). The config ships inside the package so pip users run the locked oracle;
- `eval/LOCK.sha256`, written only by the owner with `scripts/lock_oracle.py --gate N`.

**Gate 2 adds:** `src/eeg_nullcheck/probes/**`, `src/eeg_nullcheck/container.py` and `src/eeg_nullcheck/pipelines.py`.

`tests/test_oracle_lock.py` recomputes the hashes and fails on any mismatch.

Never change any of the following to alter a verdict or a result:
- a threshold, permutation count, window, guard, or scope rule;
- the naive or honest split definition;
- a default estimator;
- a probe definition.

If you believe the oracle is wrong, write a proposed ticket to `BLOCKED.md` and stop.

Never mark a test `skip`/`xfail`, add `filterwarnings("ignore")`, loosen a tolerance, or suppress `ConvergenceWarning`. Count warnings and report them (SPEC §3.5).

## 3. Locked implementation details (do not "improve" these)

- **Builders:**
  - `Lee2019_MI(train_run=True, test_run=True)` and `BNCI2014_001()`.
  - Raws come from `dataset.get_data()`. **Never use a MOABB paradigm for loading**: its default channel pick drops EOG/EMG.
  - Cue = event + `interval[0]`.
- **Container processing**, epoch-local, in this order (NC-10):
  1. slice from the **unfiltered** raw;
  2. demean;
  3. `resample_poly(..., padtype="line")` to 250 Hz;
  4. `iirnotch(Q=30)` + `sosfiltfilt` at `line_freq` (and `2·line_freq` if below 112.5 Hz).
- **Builders never download (NC-17).** MOABB calls run inside `builders._common.call_offline`. Do not remove the guard, and do not add download fallbacks.
- **Invalid P5 windows are NaN (NC-20).** Never fill them with anything else.
- **PSD is always `dsp.psd_cover`** (fully covering Welch, NC-14). Never `scipy.signal.welch` with default segmentation, which can silently drop trailing samples on 325-sample windows.
- **Pre-registration:** no script run before Gate 1 sign-off may compute, print or store an accuracy/score on demo data. `gate1_timing.py` deliberately records none.
- **No band-pass in the container.** The 1–40 Hz band-pass lives inside estimators.
- **P5 window:** cue + [−1.5, −0.2] s, sliced by sample index, with the validity rules in SPEC §3.3.
- **P4:** within-run order only. `SKIPPED (subject-level static label)` whenever labels are constant within every subject.
- **P3 Identity-Lookup:** computed under the **user** split, only over test segments whose subject is in the training fold. It reports `seen_fraction`, and returns N/A when that is 0.
- **P6:** families `eog`, `emg`, `eeg_high` (40–100 Hz with line bands excluded). Card text must use the SPEC §1 non-claim wording; never write that a band or channel "is muscle" or "is eye movement".
- **Default estimators, exactly as SPEC §3.5:** `LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000)`; `Covariances(estimator="oas")`; `TangentSpace(metric="riemann")`; `EpochBandpass` = `butter(N=4, …, output="sos", fs=250)` + `sosfiltfilt`.
- **Estimator handling:** clone every estimator (`sklearn.base.clone`) before every fit. Never reuse a fitted estimator across folds or probes.

## 4. Split hygiene (zero leakage in NullCheck itself)

- Every fitted object is fitted on training indices only. `tests/test_hygiene.py` wraps `fit` to record the indices each fit sees, and asserts that train and test are disjoint for every fold of every probe.
- The honest split must satisfy its claim: no shared subject for cross-subject, chronologically last session held out for cross-session, run-blocked or guard-gapped for within-session. Each has a test on real D-A/D-B metadata.
- Permutation nulls must follow SPEC §3.4: subject-level permutation for subject-level labels, within-run for trial-level labels. Tested.
- The P5 index assertion (SPEC §3.3 item 4) runs on real D-B and D-C metadata in CI.

## 5. Determinism

- No global RNG. All randomness comes from `numpy.random.Generator(PCG64(SeedSequence(...)))`, keyed by (config seed, dataset, subject, probe, permutation index). sklearn objects get integer `random_state` values derived the same way.
- Pin every dependency. Log any new dependency in `docs/RUNLOG.md` with a reason before adding it.
- `tests/test_determinism.py` runs the full audit on one D-B subject twice and asserts the JSON outputs are bit-identical (timestamp stripped).

## 6. Numbers come only from scripts

- Every number in `reports/`, `README.md`, the technical note, `docs/TKS_DEMO.md` or any summary must come from a generated `nullcheck-report.json` plus `results/provenance.json`. Never type a metric by hand.
- Before citing any metric, open the JSON it came from. Never quote from memory or from an earlier session.
- A surprising result (e.g. a RED verdict on D-B, or every probe GREEN on D-A) is presumed to be a NullCheck bug until a hygiene audit clears it. Write it up in `BLOCKED.md` first.
- **NullCheck output never names, scores or characterizes any third-party paper.** Demo reports use NullCheck's default pipelines only.

## 7. Scope discipline

- Build only what SPEC §2–§9 lists. SPEC §10 is out of scope even if it looks easy.
- No new probes, datasets, CLI flags, estimators or report sections without an owner-approved ticket.
- `--moabb` stays limited to the two verified datasets. `--bids` stays limited to `mne_bids.read_raw_bids` input, with numbered errors.

## 8. Working loop for unmonitored runs

1. Start: read `SPEC.md`, `docs/TICKETS.md`, and the last 50 lines of `docs/RUNLOG.md`.
2. Work on **one** ticket or SPEC item at a time, on a branch named after it.
3. Before every commit, run `pytest -q`, `ruff check` and `mypy src/`. Commit only when all three pass.
4. Append to `docs/RUNLOG.md`: date, change, commands, test summary, and every number produced with its JSON path.
5. **Stop condition:** stop and write `BLOCKED.md`, then commit and end the session, if the same test fails 3 times, or if a fix needs a locked or owner-maintained file.
6. At a gate (Days 2, 5, 9, 11), write `docs/GATE_N_PACKET.md` with the diffs since the last gate, test output and generated reports. Then stop.

## 9. Forbidden actions

- `git push --force`, rewriting history, or deleting `results/`, `reports/` or `docs/RUNLOG.md`.
- Network access, except `scripts/download.py`, `scripts/day1_verify.py`, `openneuro-py`, package installation, (on branch `v2-fm-shortcut-tax` under ticket `NC-V2-001`) read-only HTTPS GET fetches of `https://huggingface.co/braindecode/*/raw/main/README.md` and Hugging Face Hub read-only model-card metadata API endpoints for Probe P7 verification, and (on branch `v3-product-pivot` under ticket `NC-V3-001`) read-only GitHub access and read-only fetches of `.tsv`, `.json` and `README.md` files from Hugging Face datasets, never `dataset.zarr/`.
- Editing any of: `.claude/settings.json`, `CLAUDE.md`, `SPEC.md` (after Gate 1), `tests/synthetic_allowlist.txt`, `tests/test_no_synthetic.py`, `eval/LOCK.sha256`.
- Running `scripts/lock_oracle.py`. It is owner-only.

## 10. AI-assistance disclosure (required)

`README.md`, the technical note and the report footer each carry this disclosure:

> Design, hypotheses, thresholds and analysis decisions: Varun Bajpai. Implementation assisted by Claude Code under the guardrails in CLAUDE.md. All numbers generated by scripts in this repository.

Do not remove or soften it.

---

### Appendix: hard guardrails (set up by the owner)

`.claude/settings.json`. `deny` rules take effect without the folder-trust step:

```json
{
  "permissions": {
    "deny": [
      "Edit(./src/eeg_nullcheck/core/**)",
      "Write(./src/eeg_nullcheck/core/**)",
      "Edit(./eval/LOCK.sha256)",
      "Write(./eval/LOCK.sha256)",
      "Edit(./tests/synthetic_allowlist.txt)",
      "Write(./tests/synthetic_allowlist.txt)",
      "Edit(./tests/test_no_synthetic.py)",
      "Write(./tests/test_no_synthetic.py)",
      "Bash(python scripts/lock_oracle.py*)",
      "Edit(./CLAUDE.md)",
      "Edit(./SPEC.md)",
      "Edit(./.claude/**)",
      "Bash(git push --force *)"
    ]
  }
}
```

- `core/**` is only denied **after Gate 1**, because it is written on Day 2. Add those two lines when you lock it.
- Add `probes/**` and `container.py` at Gate 2.
- Shell commands can still change files. The real gate is the hash-lock test plus a git pre-commit hook that runs `pytest tests/test_oracle_lock.py tests/test_no_synthetic.py`.
