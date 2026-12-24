# Limitations and intentional failure modes (SPEC §8)

NullCheck is a battery of six probes with pre-registered, hash-locked verdict rules. Each probe can mislead in known
ways. This file lists them (FM1–FM7, SPEC §8), says how the report shows each one, and grounds each in the numbers
measured on the three demo datasets. Every number below is copied from a committed report JSON under
`results/demo/<dataset>/<estimator>/nullcheck-report.json`, with its JSON path. Nothing here was computed by hand.

All probe results are **lower bounds** on confounding. Shortcuts not covered by P1–P6 can exist (SPEC §1).

## Demo runs referred to below

| Short name | JSON | Labels | Claim (auto) |
|---|---|---|---|
| D-A psd / ts | `results/demo/ds004504/{psd-lr,ts-lr}/nullcheck-report.json` | subject-level (A vs C) | cross-subject |
| D-B psd / ts | `results/demo/bnci2014_001/{psd-lr,ts-lr}/nullcheck-report.json` | trial-level (left vs right hand) | cross-session |
| D-C psd / ts | `results/demo/lee2019_mi/{psd-lr,ts-lr}/nullcheck-report.json` | trial-level (left vs right hand) | cross-session |

All six runs use the default user split, "Naive shuffled 5-fold (common practice)" (`user_split`).

---

## FM1 — Small N gives wide CIs and coarse permutation p

**What can mislead.** With few subjects, the subject-level bootstrap CIs are wide. With 200 estimator permutations,
the smallest attainable p is 1/201 ≈ 0.0050. With 1,000 permutations (P3 lookup, P4) it is 1/1001 ≈ 0.0010. A
p-value at the floor means "no permutation reached the observed value". It does not tell you how far past the null the
observed value is.

**How it's shown.** CIs on every card, and every p is printed with its minimum attainable value
(`report/html.py::_p`, e.g. "p = 0.0050; min attainable 0.0050").

**Measured.**
- **p at the floor.** Several p-values sit exactly at 1/201 or 1/1001:
  - P6 `eog` on D-B: `probes.P6.metrics.families.eog.p` = 0.004975124378109453 (= 1/201), both estimators;
  - P6 `emg` on D-C: `probes.P6.metrics.families.emg.p` = 0.004975124378109453 (= 1/201), both estimators;
  - P3 lookup on D-A: `probes.P3.metrics.lookup_p` = 0.000999000999000999 (= 1/1001), both estimators;
  - P4 on D-C: `probes.P4.metrics.position_p` = 0.000999000999000999 (= 1/1001), both estimators.
- **One step above the floor.** P6 `eeg_high` on D-C: `probes.P6.metrics.families.eeg_high.p` = 0.009950248756218905
  (= 2/201). That is below the 0.01 AMBER threshold by one permutation. One more permutation at or above the observed
  value would have made it GREEN.
- **Wide CIs with 9–10 subjects.**
  - D-B ts: `headline.ci` = [0.576, 0.938] around 0.691; `honest.honest_ci` = [0.549, 0.917].
  - D-C ts: the P2 AMBER rests on `honest.gap_ci_pp` = [0.1, 13.5] (gap 6.4 pp). Its lower bound is only just above 0.
- With 65 subjects, D-A's CIs are much tighter: D-A psd `headline.ci` = [0.801, 0.863].

## FM2 — P5 positive from legitimate anticipation when cue order is predictable

**What can mislead.** If the class of the next trial can be predicted from the sequence, pre-cue EEG can carry label
information through genuine anticipation, not leakage.

**How it's shown.** The P4 result is shown next to P5.

**Measured.** No demo run has a P5 positive, so FM2 does not affect any demo verdict. D-C shows the configuration
where it could:
- D-C has sequence structure: P4 AMBER ("trial position weakly predicts label (p=0.0010)", `probes.P4.verdict.reason`;
  `probes.P4.metrics.position_score` = 0.570).
- D-C ts P5 is still GREEN: `probes.P5.metrics.score` = 0.502, `probes.P5.metrics.p` = 0.2338.
- D-B has no sequence signal and no P5 signal: P4 GREEN (0.528, p=0.0649) and P5 GREEN (ts 0.486, p=0.7114;
  psd 0.497, p=0.4627).
- D-A is resting state: P4 SKIPPED (subject-level static label) and P5 SKIPPED (no cue onsets).

## FM3 — P6 positive from real neural gamma, or from frontal EEG in EOG

**What can mislead.** P6 measures **non-neural shortcut sensitivity**. High-band (>40 Hz) scalp EEG mixes muscle
activity with neural gamma. EOG mixes eye movement with frontal EEG. A P6 positive therefore does not show that eye
movement or muscle activity drives the decoder. NullCheck never claims any band or channel is purely muscle or purely
ocular.

**How it's shown.** Fixed non-claim text on the P6 card. The card question is "Can these signals alone predict your
labels, and do they rival your EEG decoder?"

**Measured.** P6 is AMBER on every D-B and D-C run and GREEN on D-A. No family is RED: each AMBER family is far below
both the headline − 5 pp and the chance + 0.10 conditions.

| Run | Family | `score` | `p` | State |
|---|---|---|---|---|
| D-B ts, psd | `eog` | 0.528 | 0.0050 | AMBER |
| D-B ts, psd | `eeg_high` (48–52 and 98–102 Hz excluded) | 0.472 | 0.9801 | GREEN |
| D-C ts, psd | `emg` | 0.531 | 0.0050 | AMBER |
| D-C ts, psd | `eeg_high` (58–62 Hz excluded) | 0.524 | 0.00995 | AMBER |
| D-A ts, psd | `eeg_high` (48–52 and 98–102 Hz excluded) | 0.692 | 0.2537 | GREEN |

(JSON paths: `probes.P6.metrics.families.<family>.{score,p,state}`.) The AMBER results say these signals carry label
information above chance. They do not say whether that information is ocular, muscular or neural. P6 fits its own fixed
LogPSD + StandardScaler + LogisticRegression per family and does not use `--estimator`, so its numbers are identical
across the two estimators of each dataset.

## FM4 — P2 gap from genuine non-stationarity, not leakage

**What can mislead.** The honest split for a cross-session claim tests on the chronologically last session. Session-to-
session drift lowers the honest score whether or not anything leaked. For a cross-subject claim, the honest score also
pays the full cost of between-subject variability.

**How it's shown.** Card wording: "optimism of your split relative to your claim".

**Measured.**
- D-C ts: P2 AMBER, gap 6.4 pp [0.1, 13.5] (`probes.P2.metrics.gap_pp`, `gap_ci_pp`). With psd-lr on the same data the
  gap is 1.0 pp [−2.6, 5.8], GREEN. NullCheck cannot separate drift from leakage here. The AMBER says only that the
  naive split is optimistic relative to a cross-session claim.
- D-B: gap −0.3 pp [−1.7, 6.9] (ts) and 3.5 pp [−3.8, 8.7] (psd), both GREEN.
- D-A: gap 12.2 pp [9.6, 14.8] (psd) and 17.4 pp [12.4, 22.7] (ts), both RED. Here P3 adds independent evidence of a
  subject-identity shortcut (FM5 and below), so the gap is not read as non-stationarity alone.

## FM5 — Identity features differ from the user's own (non-Pipeline estimator)

**What can mislead.** If the estimator is not an `sklearn.pipeline.Pipeline` with ≥ 2 steps, P3 cannot reuse the
decoder's features and falls back to the `psd-lr` feature steps. The identity probe then measures what *those*
features reveal about subject identity, not what the user's decoder sees.

**How it's shown.** The P3 card states which features were used.

**Measured.** Not exercised by the demos: both default estimators are Pipelines. On D-A,
`probes.P3.metrics.identity_feature_source` = "estimator[:-1] (the decoder's own features)" for both estimators. With
those features:
- D-A psd: subject-ID accuracy 0.832 vs chance 0.015; Identity-Lookup 0.934 vs headline 0.833; p = 0.0010; P3 RED.
- D-A ts: subject-ID accuracy 0.990; Identity-Lookup 0.995 vs headline 0.901; p = 0.0010; P3 RED.

(`probes.P3.metrics.{subject_id_accuracy,subject_id_chance,lookup_accuracy,headline,lookup_p}`; `seen_fraction` 1.0.)

## FM6 — Provider-side acausal filtering before release

**What can mislead.** NullCheck processes epoch-local samples only, so it cannot leak across epoch boundaries itself.
A dataset provider may still have filtered the continuous recording acausally before release. That can smear
post-cue activity back into the pre-cue window.

**How it's shown.** The P5 provenance line, and the 0.2 s guard between the end of the P5 window and the cue (P5
window = cue + [−1.5, −0.2] s).

**Measured.**
- D-B and D-C: `probes.P5.metrics.processing` = "NullCheck epoch-local (unfiltered raw sliced by sample index)";
  `probes.P5.metrics.window_s` = [−1.5, −0.2]; `dataset.pre_valid_fraction` = 1.0.
- D-B's provider applied an online notch: the Day-1 PSD check found a weak 50 Hz peak (`docs/RUNLOG.md`, Day 1).
- Under these conditions, P5 is GREEN wherever it ran: D-B ts 0.486 (p=0.7114), D-B psd 0.497 (p=0.4627), D-C ts
  0.502 (p=0.2338).
- Through `from_epochs`, NullCheck cannot verify how user epochs were filtered. The report then marks P5 provenance
  as "user-supplied epochs (filtering history unverified)".

## FM7 — Class imbalance

**What can mislead.** With unequal classes, raw accuracy rewards predicting the majority class.

**How it's shown.** Balanced accuracy everywhere; per-class counts in the report header.

**Measured.**
- D-A is imbalanced at the segment level: `dataset.class_counts` = A 14684, C 12204 (26888 segments, 65 subjects).
  Every D-A score is balanced accuracy, with chance 0.5 (`headline.chance`).
- D-B (1296 / 1296) and D-C (2000 / 2000) are balanced.

---

## Other limitations observed in the demo runs

These are not among the pre-registered FM1–FM7, but they showed up in the measured outputs.

### L1 — `lee2019_mi/psd-lr`: P5 SKIPPED because the estimator raised

`results/demo/lee2019_mi/psd-lr/nullcheck-report.json`, `probes.P5.verdict`:
- `state` = SKIPPED;
- `reason` = "estimator raised ValueError on pre-cue windows: non-positive PSD value; refusing to clip (SPEC §3.5)".

The locked `psd-lr` takes log10 of the PSD. On at least one D-C pre-cue window, some PSD value was not positive.
The pipeline refuses to clip it, and SPEC §2.1 makes a P5 fit that raises into SKIPPED, with the exception text. The
same windows pass through `ts-lr` (D-C ts P5 GREEN, 4000 valid). So **D-C has no psd-lr P5 result**:
`not_scored` = [P3, P5]. Which subject, epoch or channel produced the non-positive value has not been diagnosed
(`BLOCKED.md`, open item 1). The skip is shown in the report, never replaced by a score.

### L2 — Under the naive default split, P1 is RED on every demo, so the summary is RED on every demo

The naive split shuffles all units together. That shares the claim's required-disjoint unit by construction:
- D-A: subjects, `probes.P1.metrics.folds_sharing_required_unit` = 5 of `n_folds` 5 (65 subjects shared);
- D-B: sessions, 45 of 45 folds (18 sessions shared);
- D-C: sessions, 50 of 50 folds (20 sessions shared).

The report summary is the worst state among P1–P6, so `summary_state` is RED for all six runs. That says the default
split does not match the claim; it does not say any shortcut was found. With the default split, read P2–P6 for
evidence about shortcuts. A user who passes a `cv` matching their claim gets a P1 that can be GREEN.

### L3 — Probes not applicable to a dataset are reported, never counted as GREEN

- D-A (resting state, subject-level labels): P4 SKIPPED (subject-level static label), P5 SKIPPED (no cue onsets).
- D-B and D-C (trial-level labels): P3 Identity-Lookup N/A (labels vary within subject); subject-ID accuracy is
  "not applicable to per-subject models" (`probes.P3.metrics.subject_id`).
- So the identity shortcut was assessed only on D-A, and sequence and pre-stimulus effects only on D-B and D-C.

### L4 — Resource cost

Measured with `/usr/bin/time -l`, single job, on the owner's 8 GB Mac:
- D-A took 13937.58 s (psd-lr) and 23773.64 s (ts-lr) wall time (`results/demo/ds004504_day8.log`). P6's
  200-permutation null over 26888 segments dominates: `probes.P6.runtime_s` = 13526.8 s and 23421.0 s.
- D-C peaked at 17956386184 B (ts-lr) and 18097812968 B (psd-lr) memory footprint, above physical RAM
  (`results/demo/day8_db_dc.log`).

A full `eeg-nullcheck demo` therefore takes about 12 hours on that machine.

### L5 — Scope

The following are out of scope for v1.0 (SPEC §10): deep-learning estimators in the demo, MOABB datasets beyond
`BNCI2014_001` and `Lee2019_MI`, BIDS input beyond `mne_bids.read_raw_bids`, continuous-data preprocessing, and any
evaluation of third-party papers.

## v3 `check_reliance` (NC-V3-001 M3)

### R1 — The 0.01 floor

A band drop below 0.01 balanced accuracy is never called reliance, even when its interval excludes 0, because swapping one band
leaks a little into the others. The floor was locked at the end of the M3 Stage 0 controls, before any M4 or M5 result. The raw
drop and its interval are always reported, so a reader can apply another rule.

### R2 — Band drops read slightly low

The swapped band is faded in and out over 10% of the window at each end, so some of each trial's own band remains. In the Stage 0
controls a decoder that uses only the swapped band lost 89% to 94% of its whole-window drop
(`results/v3/stage0/*.json`, `controls.*.bands.*.share`).

### R3 — High-band evidence is thin

The positive control for high bands (50–95 Hz decoder) rests on one dataset, Lee2019_MI, where that decoder reaches only 0.528
balanced accuracy (`results/v3/stage0/Lee2019_MI.json`, `controls.50-95 Hz decoder.whole.score`). On BNCI2014_001 it had no usable
signal, so the control was not informative there.

### R4 — Short windows

Most bands tried on 1 s windows disturb other frequencies by more than the limit and are reported as not checked. Use windows of
about 2 s or longer.

## v3 `check_predictions` and `compare` (NC-V3-001 M2)

### E1 — The position floor is one simple rule

It is a depth-3 tree on the time since the first window of the recording. It can miss a pattern, and it wastes its few splits when
training recordings are longer than test recordings. On `bcic2020_3` the last test window starts at 152 s and the last training window
at 929 s, and the registered floor gave every test window the same label. Fitted on the test period alone it reached 0.208, with
chance at 0.200 (`results/v3/exploratory.json`). A floor at chance does not show that a split is free of shortcuts.

### E2 — Intervals near six subjects are optimistic

They are percentile bootstrap intervals over subjects, which are too narrow for few subjects. If each subject has a single label, some
resamples hold one class only and are scored on that class alone: with three subjects per class, 2 in 64.

### E3 — Two scores, two weightings

`check_predictions` pools windows, so a subject with more windows counts more. `compare` averages per-subject scores, so everyone
counts once. The two can point in different directions. A subject without windows of some class is scored on the classes it has.
