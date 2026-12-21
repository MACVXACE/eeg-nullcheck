# SPEC.md — NullCheck v1.0 (`eeg-nullcheck`)

**Status:** GATE-1 CANDIDATE (Dec 17 2026; owner patches NC-10–NC-15 and findings NC-16–NC-24 applied; see `docs/TICKETS.md`). Locks at owner sign-off of `docs/GATE_1_PACKET.md`. At Gate 1, §4.3, §5, §6 and §7 lock. At Gate 2, §3 and §4.1–4.2 lock. After locking, changes only go through a numbered ticket in `docs/ORACLE_CHANGELOG.md`, signed off by the owner (Varun Bajpai).

**Package name:** `eeg-nullcheck` (import `eeg_nullcheck`, CLI `eeg-nullcheck`). Fallback: `bci-nullcheck`. Decided on Day 1 by `scripts/day1_verify.py names`. A rename is a mechanical find/replace logged in `docs/RUNLOG.md`.

**Pinned stack (checked 2026-12-16):** `moabb==1.7.2`, `mne==1.13.2`, `scipy==1.18.1`. `mne-bids`, `pyriemann`, `scikit-learn` and `matplotlib` get pinned in the lockfile on Day 1.

---

## 0. What NullCheck is

**One sentence:** give NullCheck your EEG data, your labels and your scikit-learn pipeline. It runs six confound probes and returns a single-file HTML report saying, probe by probe, whether a shortcut could explain or inflate your decoding score.

**Who it is for:** BCI and clinical-EEG ML researchers, reviewers, and neurotech teams validating a model before they make claims about it.

**How it relates to prior work:**
- `edf-privacy-audit` audits file headers.
- The waveform-identity engine from `eeg-reid-audit` is reused as probe P3. Subject fingerprinting is the mechanism behind segment-split inflation.

**Positioning (NC-22; details in `docs/PRIOR_ART.md`).** Generic leakage auditing exists: `leakproof` covers group overlap and leaky-vs-safe re-evaluation, i.e. what P1 and P2 do. The subject-identity shortcut in single-label-per-subject EEG tasks is published (Wang et al., arXiv 2410.03057). NullCheck builds on these. Its contribution is:
- one EEG-native battery (P3 Identity-Lookup, P4 within-run sequence, P5 pre-stimulus with epoch-local processing, P6 EOG/EMG/high-band) run against the user's own pipeline and MNE/MOABB/BIDS data;
- pre-registered, hash-locked verdicts;
- a single-file report.

It never claims to be the first leakage detector.

## 1. Non-claims (printed verbatim in README, report and JSON)

- **GREEN** means "these six probes did not detect a shortcut." It does **not** mean the result is valid.
- **RED** means "a shortcut can explain or inflate this score under this evaluation." It does **not** mean misconduct, and it does not prove the decoder actually used the shortcut.
- P6 measures **non-neural shortcut sensitivity**:
  - High-band (>40 Hz) scalp EEG mixes muscle activity with neural gamma.
  - EOG mixes eye movement with frontal EEG.
  - NullCheck never claims any band or channel is purely muscle or purely ocular.
- NullCheck does not evaluate, name or score any published paper. Demo results are produced by NullCheck's own default pipelines on public data.
- All probe results are **lower bounds** on confounding. Shortcuts not covered by P1–P6 can exist.

## 2. Integration contract

### 2.1 The universal entry point is the Python API

```python
from eeg_nullcheck import audit, from_arrays, from_epochs   # builders/{epochs,arrays}.py (NC-38)

ds = from_epochs(
    epochs,                    # mne.Epochs (any tmin/tmax), EEG + optional EOG/EMG channels
    labels="event",            # "event" (use epochs.events / event_id) or array-like, len == n_epochs
    subject="subject",         # metadata column name or array-like
    session=None, run=None,    # metadata column name, array-like, or None
    label_scope="auto",        # "auto" | "trial" | "subject"
    task_window=None,          # (tmin, tmax) in s for the main decoder; default = epochs' [max(tmin, 0), tmax]
    pre_window=(-1.5, -0.2),   # the locked P5 window or None; used only if the epochs span it
    line_freq=None,            # required if epochs.info["line_freq"] is None
)

ds = from_arrays(
    X, y, sfreq, ch_names, subject,           # X: (n_epochs, n_eeg, n_times), volts
    session=None, run=None, trial_index=None,
    aux=None,                                  # {"eog": (n, n_eog, n_times), "emg": (...)} or None
    X_pre=None,                                # (n, n_eeg, n_pre_times) pre-cue windows or None
    line_freq=None, label_scope="auto",
)

result = audit(
    ds,
    estimator=None,            # any scikit-learn-compatible estimator; None -> default "ts-lr"
    cv=None,                   # sklearn splitter with .split(X, y, groups) or list[(train_idx, test_idx)];
                               #   None -> the naive split (§4.2)
    claim="auto",              # "auto" | "cross-subject" | "cross-session" | "within-session"
    fit_scope="auto",          # "auto" | "pooled" | "per-subject"
    n_permutations=200,
    random_state=20261216,
    probes="all",              # or a subset, e.g. ["P1", "P2", "P3"]
    n_jobs=1,                  # additive execution control; no effect on results (NC-30)
    cache_dir=None,            # optional feature cache directory (NC-30)
    record_fits=False,         # optional per-fold fit recording (NC-30)
)
render_html(result, "nullcheck-report.html")   # from eeg_nullcheck import render_html (NC-37)
result.to_json("nullcheck-report.json")
```

**Estimator contract:**
- `fit(X, y)` and `predict(X)`, where `X` is `(n_epochs, n_channels, n_times)` float64 in volts at 250 Hz.
- NullCheck clones the estimator (`sklearn.base.clone`) for every fit, so it must be clonable.
- It must accept any `n_times`, because P5 uses shorter windows. If a P5 or P6 fit raises, that probe is `SKIPPED`, with the exception text shown in the report.

**Container (NC-38):** `from_epochs`/`from_arrays` live in `builders/` because `container.py` is Gate-2-locked. Both run the same epoch-local processing as §2.3 on each user epoch. Time 0 of the epochs is the cue. Unknown trial order stays unknown (P4 `SKIPPED (trial order unknown)`), and an invalid pre-window must be all-NaN (NC-20).

**`from_epochs` caveat:** NullCheck cannot verify how user-supplied epochs were filtered before epoching. The report marks P5 provenance as `user-supplied epochs (filtering history unverified)`. The MOABB and BIDS builders (§2.3) control all processing themselves.

### 2.2 `AuditDataset`: the container all probes read

| Field | Shape / type | Notes |
|---|---|---|
| `eeg` | `(n, n_eeg, n_task)` float64, V | **Broadband.** Epoch-local notch only; no band-pass |
| `aux` | `{"eog": (n, k, n_task), "emg": (n, m, n_task)}` | Same processing as `eeg`. A key is absent if that type is absent |
| `eeg_pre` | `(n, n_eeg, n_pre)` or `None` | P5 windows, extracted by sample index (§3.3) |
| `pre_valid` | `(n,)` bool | False where the pre-window was unavailable |
| `y` | `(n,)` | Labels |
| `meta` | DataFrame | `subject, session, run, trial_index_in_run, cue_sample, source_file` |
| `label_scope` | `"trial"` \| `"subject"` | `"subject"` if `y` is constant within every subject (auto) |
| `sfreq` | `250.0` | Fixed |
| `ch_names`, `aux_ch_names` | list[str] | |
| `line_freq` | 50 or 60 | Never guessed; error if unknown (§2.4) |
| `provenance` | dict | Builder, source paths, SHA-256 of source files, processing log |

### 2.3 Builders and container processing (locked order)

**Processing rule:** NullCheck never filters, notches or resamples continuous data. Every temporal operation acts on the samples of one epoch window only. That makes leakage across epoch boundaries impossible (§3.3).

For each epoch window `[t0, t1]` relative to its anchor:
1. Slice EEG, EOG and EMG separately from the **unfiltered** continuous Raw by sample index, at native `sfreq`.
2. Subtract each channel's mean **before** resampling (NC-10), so amplifier DC offsets cannot create edge transients.
3. Resample to 250 Hz with `scipy.signal.resample_poly(x, up, down, axis=-1, padtype="line")` (NC-10). `up`/`down` is the reduced fraction 250/sfreq; if `max(up, down) > 1000`, raise `NC-E008` (NC-16: 512 Hz needs 125/256).
4. Notch at `line_freq`, and at `2·line_freq` if that is below 112.5 Hz. Use `scipy.signal.iirnotch(f0, Q=30, fs=250)` → `tf2sos` → `sosfiltfilt`, epoch-local.

**`from_moabb(name, subjects, classes, task_window)`, CLI `--moabb`:**
- v1.0 accepts only `BNCI2014_001` and `Lee2019_MI`. Anything else raises `NC-E009` ("not in the v1.0 verified dataset list").
- Raws come from `dataset.get_data(subjects)`. **The MOABB paradigm is not used**: in moabb 1.7.2 its default channel pick keeps EEG only, which would drop P6's inputs.
- **Builders never download (NC-17).** MOABB's `data_path()`/`get_data()` silently download missing files, so builders call them with outbound connections blocked. A missing file raises `MissingDataError`. Every source file is size- and SHA-256-checked against `data/MANIFEST.sha256`.
- Invalid P5 windows are stored as NaN, and the container rejects any non-NaN invalid window (NC-20).
- Constructors: `Lee2019_MI(train_run=True, test_run=True)`, since the default loads only the `"1train"` run. `BNCI2014_001()`.
- **Cue onset** = event sample + `dataset.interval[0]·sfreq`. The offsets in this table are confirmed on Day 1 by `day1_verify.py cues`:

| Dataset | `interval` | Cue offset from event | Aux channels | `line_freq` (Day-1 PSD check) |
|---|---|---|---|---|
| BNCI2014_001 | [2, 6] | +2.0 s | 3 × EOG (EOG1–3) | 50 (verified Day 1; online notch, so the PSD peak is weak) |
| Lee2019_MI | [0, 4] | 0.0 s | 4 × EMG (EMG1–4), no EOG | 60 (verified Day 1; PSD peak ratio 1.4–8.2) |

- Task window: cue + [0.5, 2.5] s. Labels: `left_hand`, `right_hand`.

**`from_bids(root, task, label, classes, segment_s)`, CLI `--bids`:**
- Any dataset `mne_bids.read_raw_bids` can read. Verified on ds004504.
- Labels: `participants.tsv:<column>`, so `label_scope = "subject"`.
- Segmentation: non-overlapping `segment_s` windows from recording start. The trailing partial segment is dropped. Segments overlapping any annotation whose description starts with `bad` are dropped and counted.
- `line_freq` comes from the BIDS `PowerLineFrequency` sidecar field (exposed by mne-bids as `info["line_freq"]`). If absent, `--line-freq` is required.
- Channel set: the intersection across subjects, if it keeps ≥ 80% of each subject's EEG channels; otherwise `NC-E006`.

### 2.4 Validation errors (crisp, numbered, tested)

| Code | Condition | Message names |
|---|---|---|
| NC-E001 | `participants.tsv` missing | Expected path |
| NC-E002 | Label column absent | Available columns |
| NC-E003 | Requested class values absent | Values present, with counts |
| NC-E004 | Fewer than 5 subjects in any class (subject-level labels) | Per-class counts |
| NC-E005 | No EEG files for `--task` | Tasks found |
| NC-E006 | Channel intersection < 80% | Per-subject channel counts |
| NC-E007 | `line_freq` unknown | How to pass `--line-freq` |
| NC-E008 | `sfreq` not rationally resamplable to 250 Hz | Source `sfreq` |
| NC-E009 | `--moabb` dataset not in verified list | The list |
| NC-E010 | `mne_bids.read_raw_bids` failed | File path + original exception |
| NC-E011 | Estimator not clonable or not sklearn-compatible | Failing check |
| NC-E012 | `AuditDataset`, builder input, split, DSP, or locked config fails an internal consistency check (array shape/dtype/finiteness, `sfreq`, metadata/labels/trial indices, channel names, `aux`/`eeg_pre`/`pre_valid` invariants, split session/block counts, or invalid windows/classes) | Failing check and offending field, shape, or value |
| NC-E013 | P7 URL outside the NC-V2-001 read-only Hugging Face allowlist, or a repo that is not `braindecode/<name>` (raised before any socket opens) | The refused URL or repo |
| NC-E014 | Model card revision or content disagrees: commit SHA changed during the fetch; Hub metadata has no valid SHA or names another repo; README `datasets:` ≠ Hub `cardData.datasets`; snapshot folder name ≠ its `api.json` SHA; census only: a stored response fails its SHA-256, a URL returns different bytes or was not fetched in this run, the live card ≠ the pinned commit/README, or the live P7 verdict ≠ the pre-registered one | Repo or URL and the two differing values |
| NC-E015 | Model card format changed: frontmatter not a mapping or not closed by `---`; marker not followed by `## Training data`; no table, changed header or no separator line; a row without 4 cells or without a backticked id | The offending line or value |
| NC-E016 | Frozen-embedding file fails a Module B check: sidecar, file SHA-256, npz keys, provenance schema, array dtype/shape/finiteness, P5 pre-window table, channel names or renames, model kind or card fields, container fields or hash, per-epoch or per-P5-window SHA-256 | Which check failed and the two values |
| NC-E017 | A cached P6 null is unreadable, or fails its stored key pre-image, its checksum, or the recomputation of permutations 0–1 | Cache file path and the failed check |

Every error is a subclass of `NullCheckError`. **No error path falls back to other or substitute data.**

### 2.5 CLI (scoped; the Python API covers everything else)

```
eeg-nullcheck run --moabb BNCI2014_001 --classes left_hand,right_hand [--subjects 1 2 ...] \
                  [--estimator ts-lr|psd-lr] --out reports/bnci2014_001/
eeg-nullcheck run --bids /data/ds004504 --task eyesclosed --label participants.tsv:Group \
                  --classes A,C --segment 2.0 [--estimator ts-lr|psd-lr] --out reports/ds004504/
eeg-nullcheck demo        # runs the three locked demo configs in configs/demo/*.yaml
eeg-nullcheck report nullcheck-report.json --out reports/x/   # re-render HTML + figures only (NC-36)
```

Task name `eyesclosed`, verified Day 1 (snapshot `1.0.9`).

## 3. Evaluation model

### 3.1 Scopes (auto rules; a user override is recorded in the report)

- **`label_scope`:** `"subject"` if `y` is constant within every subject, else `"trial"`.
- **`claim`:**
  - `cross-subject` if `label_scope == "subject"`;
  - else `cross-session` if every subject has ≥ 2 sessions;
  - else `within-session`.
- **`fit_scope`:** `pooled` if `label_scope == "subject"`, else `per-subject`.

### 3.2 Splits

- **User split:** `cv` if given. Otherwise the **naive split**: `StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)` over the fit-scope units. That means all segments for pooled fits, and each subject's trials across sessions for per-subject fits. The report labels it "Naive shuffled 5-fold (common practice)".
- **Honest split** (depends on `claim`):
  - `cross-subject`: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)` grouped by subject. Pooled.
  - `cross-session`: per subject, train on all sessions except the chronologically last, test on the last. One direction only.
  - `within-session`: per subject and session, `LeaveOneGroupOut` over runs if there are ≥ 2 runs. Otherwise 5 contiguous chronological blocks, dropping 2 trials on each side of every internal boundary.
- **Headline:** the score under the user split.

### 3.3 Leakage guarantees for P5 (and everywhere else)

1. Epoch-local processing (§2.3) means no sample outside an epoch window influences that epoch.
2. The P5 window is cue + [−1.5, −0.2] s. Its end is ≥ 0.2 s before cue onset. The guard also absorbs cue-marker jitter and any acausal filtering done by the dataset provider before release.
3. Each pre-window is invalid (`pre_valid = False`) if it starts before the recording begins, or overlaps the previous trial's **full imagery period** (previous cue + `interval[1] − interval[0]`; NC-18, stricter than the task window).
4. A unit test asserts on real metadata that every sample index used by P5 is `< cue_sample − round(0.2·sfreq_native)`.

### 3.4 Metric, aggregation, statistics

- **Metric:** `sklearn.metrics.balanced_accuracy_score`. Chance = 1 / n_classes.
- **Aggregation:**
  - Pooled: one score over all test predictions, concatenated across folds.
  - Per-subject: the median of per-subject scores, each computed from that subject's concatenated test predictions.
- **CIs:** subject-level bootstrap with B = 10,000 on the predictions. P2's gap uses paired resampling (same subjects for both scores).
- **Permutation nulls (label scope decides how labels are shuffled):**
  - `label_scope="subject"`: each subject's label is permuted across subjects, and all its segments inherit the new label.
  - `label_scope="trial"`: labels are shuffled within each run, keeping per-run class counts.
  - The permuted labels are re-fitted under the probe's own split. For per-subject scope, the null statistic is the median over subjects of one simultaneous permutation.
  - p = (1 + #{null ≥ observed}) / (n_perm + 1). Estimator probes use `n_perm = 200`; P3-lookup and P4 use 1,000.

### 3.5 Default estimators (locked)

- **`ts-lr`:**
  1. `EpochBandpass(1, 40)` = `butter(N=4, Wn=[1, 40], btype="bandpass", output="sos", fs=250)` + `sosfiltfilt`, epoch-local;
  2. `pyriemann.estimation.Covariances(estimator="oas")`;
  3. `pyriemann.tangentspace.TangentSpace(metric="riemann")`;
  4. `StandardScaler()`;
  5. `LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000)`.
- **`psd-lr`:**
  1. `EpochBandpass(1, 40)`;
  2. log10 PSD from `dsp.psd_cover` (NC-14), keeping bins 1–40 Hz. This is Welch with Hann window, constant detrend, density scaling, `nperseg=250` (1 Hz bins), over **fully covering** segments: `k = ceil((n − 250)/125) + 1` segments starting at `round(linspace(0, n − 250, k))`.
     - For n = 500 the starts are 0/125/250, identical to `scipy.signal.welch(nperseg=250, noverlap=125)` (unit-tested).
     - For P5's n = 325 the starts are 0/75, so no trailing sample is dropped.
     - n < 250 raises an error.
  3. `StandardScaler()`;
  4. the same `LogisticRegression`.
- Every `ConvergenceWarning` is counted and shown on the relevant probe card. Warnings are never silenced.

## 4. Probes

### 4.1 Definitions

**P1 — Split audit (static, no model).**
- For every user-split fold, count the subjects, sessions and runs that appear in both train and test.
- The **required-disjoint unit** follows the claim: subject for `cross-subject`, session (within subject) for `cross-session`, run for `within-session`.
- Counts at all three levels are always shown.

**P2 — Honest re-split.**
- Clone the estimator and score it under the honest split (§3.2).
- `gap_pp = 100·(headline − honest)`, with a paired bootstrap CI.
- If the user split equals the honest split (same fold memberships), the result is GREEN with the note "your split already matches the claim".

**P3 — Identity probe and Identity-Lookup shortcut.**
- *Identity features:* if the estimator is an `sklearn.pipeline.Pipeline` with ≥ 2 steps, use `estimator[:-1]` (the same features as the decoder). Otherwise use the `psd-lr` feature steps, and say so on the card.
- *Subject-ID accuracy (context, no verdict):* under the user split, fit `StandardScaler + LogisticRegression(lbfgs, C=1, max_iter=1000)` to predict subject ID. Report top-1 accuracy over test segments whose subject appears in that fold's training set. Chance = 1 / n_subjects_in_train.
- *Identity-Lookup accuracy (verdict; `label_scope == "subject"` only):*
  1. For each test segment, predict a subject ŝ with the identity model.
  2. Output ŝ's training label (constant per subject).
  3. Score balanced accuracy against the true labels, over segments whose true subject is in the training fold.
  4. Report `seen_fraction`. If `seen_fraction == 0` (every subject held out), the result is **N/A (no test subject is in the training set: lookup impossible)**.
  5. Null: 1,000 subject-level label permutations, applied to the subject→label map only. The identity model is not refit. Each permutation's statistic is the balanced accuracy of `L_perm(ŝ)` against the **unpermuted** `y_true` (NC-11).
- For `label_scope == "trial"`, the Identity-Lookup verdict is **N/A (labels vary within subject)**. Subject-ID accuracy is still reported when `fit_scope == "pooled"`.

**P4 — Time-only probe (within-session / within-run trial order only).**
- **`SKIPPED (subject-level static label)`** whenever `label_scope == "subject"`. File or subject order is never treated as time.
- Also `SKIPPED (trial order unknown)` if `trial_index_in_run` is missing.
- **Feature:** `trial_index_in_run` and its normalized position `index / (n_trials_in_run − 1)`. No EEG at all.
- **Model:** `DecisionTreeClassifier(max_depth=3, random_state=seed)`.
- **Split:** per subject, `LeaveOneGroupOut` over runs (a run = a (session, run) pair). Subjects with fewer than 2 runs are excluded and counted. If no subject qualifies, the result is SKIPPED with that reason.
- **Sub-test A (trial position):** median over subjects. Null: within-run label shuffle, 1,000 permutations.
- **Sub-test B (sequence structure, NC-12):** within-run lag-1 label agreement (fraction of consecutive trials sharing a label), pooled over runs. Compared with its expectation under the same within-run shuffle (mean of 1,000 permutations), with permutation p. This catches counterbalanced and blocked sequences that a position classifier misses.
- **P4 verdict** = the worse of sub-tests A and B (§4.3).

**P5 — Pre-stimulus probe.**
- `SKIPPED` if there are no cue onsets, if `eeg_pre` is `None`, or if more than 20% of epochs have `pre_valid == False` (reason shown).
- Clone the estimator and fit/score it on `eeg_pre` under the **user split**, using only valid epochs.
- Report the score, permutation p, and the headline for comparison.

**P6 — Non-neural shortcut sensitivity.**
- **Families**, each run only if present:
  - (a) `eog`: log10 Welch PSD of EOG channels at 1–100 Hz, excluding line bands.
  - (b) `emg`: the same for EMG channels.
  - (c) `eeg_high`: log10 PSD (`psd_cover`) of EEG channels at 40–100 Hz, **excluding `line_freq ± 2 Hz` and `2·line_freq ± 2 Hz`** (D-A/D-B: 48–52 and 98–102 Hz; D-C: 58–62 Hz).
- **Excluded line bands:** `line_freq ± 2 Hz` and `2·line_freq ± 2 Hz`, where these fall below 112.5 Hz.
- **Model:** `StandardScaler + LogisticRegression(lbfgs, C=1, max_iter=1000)`, under the **user split**.
- **Card text:** "Can these signals alone predict your labels, and do they rival your EEG decoder?" plus the §1 P6 non-claim.

### 4.2 Execution order and caching (NC-11)

1. Run P1.
2. Fit the headline. Cache all predictions and per-fold fitted feature transforms (`results/cache/`, keyed by content hash).
3. Run P2, P3, P4, P5, P6.
4. Run the permutation nulls last.
   - **Built-in `ts-lr`/`psd-lr`** (every step before the classifier ignores `y`): for each fold, fit `estimator[:-1]` on the fold's training epochs once, cache the train/test features, and refit **only the final classifier** per permutation. The same applies to P6 (`LogPSD` + `StandardScaler`).
   - **Custom user estimators** may contain supervised transformers, so each permutation refits the full pipeline.
   - P3-lookup and P4 never refit EEG models.

### 4.3 Verdict rules (LOCKED at Gate 1 via `src/eeg_nullcheck/core/locked.yaml`)

`Δ = headline − chance`. All values are balanced accuracy.

| Probe | RED | AMBER | GREEN | Other states |
|---|---|---|---|---|
| P1 | Any fold shares a required-disjoint unit | — | No shared required unit | — |
| P2 | gap ≥ 10 pp and CI lower bound > 0 | gap ≥ 3 pp and CI lower bound > 0 | Otherwise | — |
| P3 lookup | p < 0.01 and lookup ≥ headline − 5 pp **and** lookup ≥ chance + 0.10 | p < 0.01 and lookup ≥ chance + 0.5Δ | Otherwise | N/A (§4.1); N/A if Δ ≤ 0.05 |
| P4 (worse of A, B) | A: p < 0.01 and score ≥ chance + 0.15. B: p < 0.01 and lag-1 ≥ expected + 0.15 | A or B: p < 0.05 | Otherwise | SKIPPED (§4.1) |
| P5 | p < 0.01 and score ≥ chance + 0.5Δ | p < 0.05 | Otherwise | SKIPPED (§4.1); N/A if Δ ≤ 0.05 |
| P6 (per family) | p < 0.01 and score ≥ headline − 5 pp **and** score ≥ chance + 0.10 | p < 0.01 | Otherwise | SKIPPED if family absent; N/A if Δ ≤ 0.05 |

- P6 overall = the worst family.
- **Report summary** = the worst state among P1–P6. RED ranks above AMBER, then GREEN. SKIPPED and N/A are listed separately and never counted as GREEN.
- **Near-chance guard (NC-13):** if `Δ = headline − chance ≤ 0.05` (with a 1e-9 float tolerance), P3, P5 and P6 report `N/A (headline near chance)`. Their headline-relative rules are unstable there.
- These thresholds are pre-registered judgment calls, locked before any probe result on demo data exists. Rationale: `docs/THRESHOLDS.md`.

## 5. Report artifact: `nullcheck-report.html`

- **One self-contained file:** inline SVG charts (matplotlib `svg` backend), inline CSS, no JavaScript beyond `<details>` toggles, no network requests, ≤ 5 MB.
- **Status chips always carry their word** (RED / AMBER / GREEN / SKIPPED / N/A), so the report never relies on colour alone. High-contrast palette.
- **Layout, top to bottom:**
  1. **Header:** dataset, n subjects / epochs, `label_scope`, `claim`, `fit_scope`, estimator `repr`, user-split description.
  2. **Verdict strip:** the headline next to the honest score in large type, the gap with its CI, and the summary chip.
  3. **Six probe cards:**
     - chip;
     - main number;
     - a small SVG showing the observed value against the permutation-null histogram (or a bar for P1);
     - one plain-English sentence on what it measures;
     - one sentence on what it does **not** mean.
  4. **Identity panel (P3):** bars for headline / Identity-Lookup / chance, plus the subject-ID confusion heatmap (≤ 100 subjects; otherwise a top-k summary).
  5. **Provenance footer:** package versions, git SHA, config SHA-256, data SHA-256s, seed, `n_permutations`, runtime, the §1 non-claims, and the AI-assistance disclosure line.
- **`nullcheck-report.json`:** every number in the HTML, with `schema_version: "1.0"`.
- Report generation is deterministic apart from the timestamp. Tests compare outputs with the timestamp stripped.

## 6. Demo datasets and pre-registered hypotheses

| ID | Dataset | Access | Task | Role |
|---|---|---|---|---|
| D-A | OpenNeuro **ds004504**, Miltiadous et al. 2023 (CC0; 36 Alzheimer's, 23 frontotemporal dementia, 29 control; 19-channel resting state, 500 Hz) | `openneuro-py`, snapshot **`1.0.9`**, raw only (`--exclude derivatives`) | A vs C, 2.0 s segments, `label_scope = "subject"` | Expected RED case. The same phenomenon is already shown in prior work (`docs/PRIOR_ART.md`); D-A is a demonstration, not a discovery |
| D-B | `BNCI2014_001` (CC-BY-ND-4.0 per MOABB) | MOABB | left vs right, cue + [0.5, 2.5] s | Expected mostly GREEN; P6 = EOG |
| D-C | `Lee2019_MI(train_run=True, test_run=True)`, **subjects 1–10** (CC0-1.0 per DataCite DOI 10.5524/100542) | MOABB 1.7.2 (GigaDB `.mat` files from Wasabi S3 via `Lee2019_URL`; `nemar_id` nm000338 is metadata only, NC-34) | left vs right, cue + [0.5, 2.5] s | Exploratory; P6 = EMG |

**Hypotheses.** Each can fail. Failures are reported, never removed.
- **H1:** On D-A with `psd-lr`, P2 is RED (gap ≥ 10 pp, CI lower bound > 0).
- **H2:** On D-A with `psd-lr`, P3 Identity-Lookup is RED (lookup ≥ headline − 5 pp).
- **H3:** On D-B with `ts-lr`, P4 and P5 are both GREEN.
- **H4 (exploratory, no direction):** P6 on D-B (EOG) and D-C (EMG).
- **H5 (exploratory):** P2 gap on D-C (naive vs cross-session).

**D-C scope (pre-registered Day 1, NC-15):** subjects 1–10 only. Reason: moabb 1.7.2 pulls Lee2019 from GigaDB (Wasabi S3, `Lee2019_URL`) at about 1.14 GB per subject, against ~47 GiB of free disk. Recorded before any result was computed. Nothing else is subsetted.

**D-C contingency (pre-registered Dec 17 2026, NC-35):** if by Day 8 (Dec 24) fewer than 10 of Lee subjects 1–10 load and pass the manifest check, D-C runs on exactly those that do, listed in RUNLOG before the run. H5 stays exploratory and the report states the deviation.

## 7. Sanity gates (blocking, on real data)

- **S1:** On D-A, P1 reports subject overlap in **every** naive fold and none in the honest split.
- **S2:** On D-A under the honest split, Identity-Lookup is N/A with `seen_fraction == 0`.
- **S3:** On D-A, P4 returns `SKIPPED (subject-level static label)`.
- **S4:** On D-B and D-C, the P5 index assertion (§3.3 item 4) holds for every epoch.
- **S5:** On D-B, the naive headline is > chance with CI lower bound > 0.5. If not, the pipeline is broken.
- **S6:** The container contains EOG for D-B and EMG for D-C. If either is missing, the loader is broken.

## 8. Intentional failure modes (measured and reported in `docs/LIMITATIONS.md` and the report)

| FM | What can mislead | How it's shown |
|---|---|---|
| FM1 | Small N gives wide CIs and coarse permutation p (minimum p = 1/201) | CIs on every card; minimum attainable p printed |
| FM2 | P5 positive from legitimate anticipation when cue order is predictable | P4 result shown next to P5 |
| FM3 | P6 positive from real neural gamma, or from frontal EEG in EOG | Fixed non-claim text on the card |
| FM4 | P2 gap from genuine non-stationarity, not leakage | Card wording: "optimism of your split relative to your claim" |
| FM5 | Identity features differ from the user's own (non-Pipeline estimator) | Card states which features were used |
| FM6 | Provider-side acausal filtering before release | P5 provenance line; 0.2 s guard |
| FM7 | Class imbalance | Balanced accuracy everywhere; per-class counts in the header |

## 9. Definition of Done (Day 12, Dec 28 2026)

1. `pip install -e .` and then `eeg-nullcheck demo` regenerates all three demo reports from downloaded data, with `results/provenance.json`.
2. `pytest` passes in CI:
   - the AST synthetic/continuous-filter gate;
   - the oracle-lock hash test;
   - determinism (two identical runs on one subject are bit-identical);
   - split-hygiene tests;
   - the P5 index test;
   - NC-E001–E011 error tests (built on real dataset files with fields removed in a temporary copy).
3. The Python API works on (a) `mne.Epochs` and (b) NumPy arrays. Both are shown in `examples/`, using real data only.
4. README:
   - a 10-second screenshot/GIF of the D-A report;
   - quickstart;
   - Python API first;
   - non-claims;
   - limitations;
   - dataset licences;
   - the AI-assistance disclosure.
5. A 4–6 page technical note covering H1–H5 outcomes, FM1–FM7, and the threshold rationale.
6. `docs/TKS_DEMO.md`: the scripted 60-second demo with exact commands.
7. All Gate 1–4 tickets are closed.

## 10. Out of scope for v1.0, and the roadmap

**Out of scope for v1.0:**
- deep-learning estimators in the demo (they work through the API if sklearn-compatible, but aren't tested);
- GPU;
- web UI;
- any BIDS dataset beyond `mne_bids.read_raw_bids` support;
- any `--moabb` dataset beyond the two verified ones;
- continuous-data preprocessing;
- the privacy/re-identification report;
- evaluating third-party papers.

**v2.0:**
- a GitHub Action that fails CI when a probe goes RED;
- a braindecode/skorch estimator test suite;
- more verified MOABB datasets;
- a MOABB evaluation hook proposal.

**v3.0:**
- reviewer mode (audit from a released dataset + code);
- the privacy module (the waveform re-identification report);
- an online/pseudo-online causality probe.

### Owner-Approved Ticket `NC-V2-001` (Branch `v2-fm-shortcut-tax`, 2026-12-19)

Authorized strictly outside locked `eval/LOCK.sha256` files (`core/**`, `probes/**`, `container.py`, `pipelines.py`):
1. **Probe P7 (`src/eeg_nullcheck/fm/contamination.py`):** Pretraining contamination auditor parsing live Braindecode Hugging Face model cards (`datasets:` frontmatter, `private:` corpora, incomplete-list disclaimers) with card commit-SHA provenance and conservative `RED`/`AMBER`/`GREEN` verdicts.
2. **Frozen-Embedding Audit Bridge (`src/eeg_nullcheck/fm/embeddings.py`) + Standalone GPU Extractor (`scripts/extract_fm_embeddings.py`):** Audits pre-extracted `.npz` foundation-model embeddings (with SHA-256 provenance) under locked P1–P6 semantics plus Embedding Subject-Fingerprinting Ratio; `.venv/` stays pure NumPy/SciPy/MNE/sklearn (zero `torch`/`braindecode` installed in `.venv/`).
3. **Dataset-Level P6 Null Cache & Live Progress Logging (v2 harness):** Caches P6 null distributions keyed by `(dataset_sha256, split_hash, seed, n_perm)` so additional models on the same dataset reuse the identical P6 null without re-running 200 permutations, with live `stderr` ETA progress.
4. **"The EEG Shortcut Tax" Census (`scripts/shortcut_census.py`):** Resumable multi-dataset benchmark across Classical decoders vs. Frozen EEG Foundation Models outputting hashed JSON, Markdown table, and SVG figure.
5. **CI Action & Upstream RFC:** Minimal GitHub Action (`action.yml`) plus code-backed integration RFCs for Braindecode and MOABB.

## 11. Repo layout

```
src/eeg_nullcheck/core/locked.yaml                 # thresholds, n_perm, seed, windows, guard (hash-locked at Gate 1)
configs/demo/{ds004504,bnci2014_001,lee2019_mi}.yaml
src/eeg_nullcheck/
  api.py  cli.py  errors.py
  container.py  builders/{moabb.py,bids.py,epochs.py,arrays.py}  dsp.py
  core/{splits.py,stats.py,verdicts.py}         # LOCKED at Gate 1
  probes/{p1_split.py,p2_resplit.py,p3_identity.py,p4_time.py,p5_prestim.py,p6_nonneural.py}  # LOCKED at Gate 2
  pipelines.py  report/{html.py,json.py,figures.py}
eval/LOCK.sha256
scripts/{download.py,day1_verify.py}
tests/unit/  tests/realdata/ (needs downloaded data; fails hard, never skips)  tests/synthetic_allowlist.txt
scripts/{lock_oracle.py (owner only), gate1_timing.py, gate1_packet.py}
examples/{from_epochs.py,from_arrays.py}
results/  results/cache/  reports/
docs/{TICKETS.md,ORACLE_CHANGELOG.md,THRESHOLDS.md,LIMITATIONS.md,DATA_LICENSES.md,RUNLOG.md,TKS_DEMO.md}
```

## 12. Schedule (Dec 17–28) and gates

| Day | Date | Work | Gate |
|---|---|---|---|
| 1 | Dec 17 | `day1_verify.py` (names, ds004504, cues); D-A download; licences; scaffold | — |
| 2 | Dec 18 | `container.py`, `dsp.py`, builders (MOABB + BIDS), `core/` (splits, stats, verdicts), `locked.yaml`, timing | **Gate 1** |
| 3 | Dec 19 | P1, P2 + default pipelines | — |
| 4 | Dec 20 | P3 (identity + lookup), P4 | — |
| 5 | Dec 21 | P5, P6; S1–S6 on real data | **Gate 2** |
| 6 | Dec 22 | HTML/JSON report, figures | — |
| 7 | Dec 23 | Python API on Epochs/arrays, CLI, NC-E errors, examples | — |
| 8 | Dec 24 | Full demo runs D-A, D-B, D-C | — |
| 9 | Dec 25 | H1–H5 write-up, FM1–FM7, limitations | **Gate 3** |
| 10 | Dec 26 | Packaging, README, GIF, technical note | — |
| 11 | Dec 27 | TKS demo script + rehearsal, outreach drafts | **Gate 4** |
| 12 | Dec 28 | Buffer only. No features. | — |

## Appendix: decisions incorporated before Gate 1

| Ticket | Decision |
|---|---|
| NC-01 | Broadband container plus separate EOG/EMG. The 1–40 Hz filter lives inside the estimator. P6 framed as non-neural shortcut sensitivity |
| NC-02 | P4 limited to within-run trial order. `SKIPPED (subject-level static label)` for subject-level labels |
| NC-03 | P5 window ends ≥ 0.2 s before the cue, **plus** epoch-local processing (no continuous filtering anywhere), which removes the backward-leakage path at its source |
| NC-04 | Identity-Lookup accuracy under the user split, with `seen_fraction` and N/A logic |
| NC-05 | Python API is the universal entry point. CLI `--bids` limited to mne-bids-readable data and `--moabb` to two verified datasets, with numbered errors |
| NC-06 | Day-1 verification script (names, ds004504, cues/aux/pre-window) |
| NC-07 (found) | The moabb 1.7.2 paradigm keeps EEG only by default, so builders use `dataset.get_data()` raws |
| NC-08 (found) | Lee2019 has 4 EMG and no EOG; BNCI2014_001 has 3 EOG. P6 families differ per dataset |
| NC-09 (found) | `Lee2019_MI()` defaults to `test_run=False`; the builder passes `test_run=True` |
| NC-10 … NC-24 | Day-2 owner patches and findings. Full list with status: `docs/TICKETS.md` |
| NC-34 | Lee2019 source corrected: GigaDB via Wasabi S3 (`Lee2019_URL`), not NEMAR; `nm000338` is metadata only |
| NC-35 | D-C contingency pre-registered (§6) |
