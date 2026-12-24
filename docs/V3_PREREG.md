# V3 pre-registration: Stage A on the public OpenEEGBench splits

**Status:** SIGNED by the owner, 2026-12-24 (§9), ticket `NC-V3-001` M5. At signing, `scripts/v3_proof.py` is not written and has
not been run. It may run only after this file is committed.

**Scope (owner decision, 2026-12-24).** Stage A only: metadata of the eight public OpenEEGBench datasets, at the revisions and
splits configured in `open-eeg-bench` 0.6.0. No `dataset.zarr/`, no GPU, no pretrained weights. Hypotheses V2 and V3 of the
blueprint (`docs/V3_ARCHITECTURE.md` §4, Stage B) are dropped, not tested. A study of fine-tuned models may follow after 3.0.0.

This audits public benchmark configurations. It does not score or characterise any paper, model or leaderboard entry.

| Part | Status | Section |
|---|---|---|
| Facts seen before this file | Already observed. Reported as such, never as a prediction | §1 |
| Facts that follow from the configuration | Known without data. Reported as such | §2 |
| **Floors on five datasets** | **Pre-registered** | §3 |
| Descriptive tables | No prediction | §4 |
| Reliance of local PyTorch models | Already observed. Repeated for the record | §5 |

---

## 1. Already observed before registration

None of these is a prediction, and none may be described as one in the README, release notes or an upstream issue.

**O1. Small test sets.** `chbmit` has 2 test subjects, `bcic2a` 3 and `arithmetic_zyma2019` 4. The other counts are known too:
`isruc_sleep` 10, `bcic2020_3` 15, `physionet` 20, `faced` 23, `mdd_mumtaz2016` 28 (`results/v3/openeegbench_windows.json`).
*The test-set-size result, planned as Stage A's primary proof, is therefore fully observed. It stays the main practical message,
but it is a count, not a confirmed hypothesis.*

**O2. Repeated cue order on `bcic2a`.** Trials start at the same times in all nine subjects. In the second session eight of nine
share one cue order; in the first, five share one order and two another (`BLOCKED.md`, 2026-12-24, scratch check).

**O3. Every floor on `bcic2a`.** The M4 examples printed the group, position and neighbour floors for its OpenEEGBench split,
using local recordings of the same trials. The position floor is above chance; the other two are at chance. `check_split` found no
error. **All of `bcic2a` is therefore excluded from §3.**

**O4. One label per recording.** Every recording of `arithmetic_zyma2019` and `mdd_mumtaz2016` has a single label, so
`check_reliance` does not apply. On `chbmit` it could cover 136 of 2140 test windows, from one subject.

**O5. Layout.** Window lengths (3 to 30 s), window, recording and subject counts, 200 Hz sampling, and that no recording has two
windows with the same start or windows out of order.

**O6. Raw rows.** The first three event rows of one recording each of `physionet` and `faced` were displayed in M1.

**Not looked at:** for the seven datasets other than `bcic2a`, no floor, no label-by-time table, no comparison of label order between recordings
and no `check_split` result has been computed or displayed.

---

## 2. Known from the configuration, without data

- **Seven splits hold out subjects.** No subject or recording is on both sides, so `check_split` can report no shared subject and
  no overlap. `bcic2020_3` splits by `run` within the same 15 subjects, so it supports a `cross-run` claim, not a
  `cross-subject` one. `check_split` is run to confirm that the files match the configuration. An error would be a surprise: stop
  (§7).
- **On those seven, the group and neighbour floors equal chance.** Both need a training window from the test subject or
  recording. Only the position floor can carry information.

---

## 3. Pre-registered

**Measure.** Balanced accuracy, pooled over test windows, of a floor's predictions: a rule fitted on the labels and metadata of the
training rows, with no EEG. The rules are those of `src/eeg_nullcheck/floor.py` at commit `0664518`; position is a depth-3 tree on the
time since the first window of the recording. Validation rows are not used.

**Rule for "above chance".** Both must hold:
1. the lower end of the 95% percentile interval (2000 resamples of test subjects, as in `check_predictions`) is above 1/K, where
   K is the number of classes;
2. the floor is at least 0.02 above 1/K, so that a trivial excess does not count.

Anything else is "not above chance". That is not evidence that the floor equals chance; the interval is always printed.

**Predictions.** Each is scored right or wrong on its own.

| ID | Dataset (test subjects) | Floor | Prediction | Confidence and reason |
|---|---|---|---|---|
| **V1** | `bcic2020_3` (15) | Any of the three | At least one above chance | Low. The blueprint's hypothesis, kept. The only public default split that is not by subject |
| **P1** | `isruc_sleep` (10) | Position | Above chance | High. Sleep stages follow time of night. Mostly a check of the instrument, and physiology rather than a flaw |
| **P2** | `physionet` (20) | Position | Not above chance | Moderate. Assumes that cue order varies, which `bcic2a` shows cannot be taken for granted |
| **P3** | `faced` (23) | Position | Not above chance | Low. Assumes that video order varies between subjects |
| **P4** | `mdd_mumtaz2016` (28) | Position | Not above chance | Moderate. One label per recording; only recording length could carry information |

`chbmit` (2 test subjects) and `arithmetic_zyma2019` (4) get no interval, so **no prediction is made**. Their position floors
are unseen and will be printed per subject, as description only.

**Multiplicity.** V1 looks at three floors and P1 to P4 at one each: seven looks. If every floor were at chance, about 0.2 would
pass by accident at 2.5% each. The README must give all seven results, not only those above chance.

**What a floor above chance means.** "This split lets a model reach X without EEG." It does not show that any model does so.

**Limits, stated in advance**
- Intervals cover the choice of test subjects, with the fitted rule held fixed. They do not cover a new stimulus order. If many
  subjects share one order, the interval is too narrow for claims beyond this split.
- One rule for time (a depth-3 tree) can miss other patterns.
- Hub metadata only. Errors in the hosted labels or times would pass through.

---

## 4. Descriptive tables, no prediction

- **D1. What each test set can resolve.** For the eight test-subject counts of O1: the smallest two-sided p an exact sign-flip test
  can give (2/2ⁿ), and the smallest mean difference, in standard deviations of the per-subject differences, that a paired t-test
  detects with 80% power at 0.05. Both follow from the known counts; no model is involved.
- **D2. Repeated label order.** The share of test recordings whose full sequence of window times and labels also occurs in a training
  recording, for all eight datasets. It helps to explain §3. `bcic2a` is already observed (O2).
- **D3. All floors** for all eight datasets, with `bcic2a` marked as already observed.

---

## 5. Local PyTorch reliance: already observed

These results exist and were seen in M3 and M4. M5 repeats the examples once with unchanged settings, so that README numbers come from
a committed file. It is a record, not a test of a hypothesis.

- Stage 0 controls: `results/v3/stage0/BNCI2014_001.json` and `Lee2019_MI.json`. Not rerun.
- `examples/braindecode_audit.py` and `examples/openeegbench_audit.py` on local `BNCI2014_001`: the networks lose accuracy when
  8–30 Hz is swapped, and no drop is detected for 55–95 Hz.
- The caveats of `docs/LIMITATIONS.md` R1 to R4 go with every README number, including the thin high-band evidence.
- No reliance result is claimed for any OpenEEGBench dataset as hosted, or for any pretrained model.

If a repeated number differs from what M4 printed, both are reported and the cause is found before release.

---

## 6. How it runs

- **Script:** `scripts/v3_proof.py`, written after sign-off, run in `.venv-torch` because it reads OpenEEGBench's configurations. It
  uses the public v3 functions and `floor.py`, with no new method in `src/`.
- **Development uses `bcic2a` only**, which is already observed. The other datasets are first read in the registered run.
- **Input:** `*_events.tsv` at the pinned revisions. `value` is the label, `sample` the start, and `sample + duration × 200` the stop.
  Each file is one recording. Training and test rows come from the configured `train_values` and `test_values`.
- **Output:** `results/v3/stage_a.json`, then `results/v3/reliance.json`. README numbers come from these and from
  `results/v3/openeegbench_windows.json` and `results/v3/stage0/`.
- **One run counts.** A rerun is allowed only after a crash or a proven bug. It is logged in `docs/RUNLOG.md`, with the first output kept.
- **One process at a time.** Stage A, each example and each test group run strictly one after another on the 8 GB Mac, never
  overlapping and never in the background beside another job.

---

## 7. Stop rules

Stop, write `BLOCKED.md` and report before going on if:
- a file is missing, or a count differs from `results/v3/openeegbench_windows.json`;
- `sample` and `onset × 200` disagree, or a class is absent from the test rows of a dataset in §3;
- `check_split` reports an error on any configured split;
- a group or neighbour floor differs from chance on a split by subject (§2 says it cannot);
- `bcic2a` does not reproduce O3.

A surprising result is presumed to be a NullCheck bug until checked (CLAUDE.md §6). The prediction is still scored as registered.

---

## 8. What each outcome leads to

The blueprint's kill rule needed V1, V2 and V3 to fail. With V2 and V3 dropped, it is replaced by:

| Outcome | Consequence |
|---|---|
| V1 holds, or P2, P3 or P4 is above chance | The README may say that floors found label information outside the EEG on unseen public splits, naming each dataset |
| None of them is above chance | The README says so. `bcic2a` is the only example, labelled as found before registration. Floors are not the headline feature |
| P1 fails | The position floor missed a well-known effect. Stop, and find out why before release |

Release of 3.0.0 does not depend on a positive result. In every case §3 is published in full, wrong predictions included.

---

## 9. Sign-off

By signing, the owner fixes §3, §6, §7 and §8. Later changes go in a dated addendum, never in the text above.

Owner: Varun Bajpai  Date: 2026-12-24

Approved as drafted, recorded by Claude Code from the owner's written message: V1 and P1 to P4 with their confidence levels, the 95%
interval plus 0.02 margin rule, the revised kill rule (§8), and development on `bcic2a` only before the single registered run.

---

## Addendum 1, 2026-12-24: the number of classes K

**Owner-approved by Varun Bajpai, 2026-12-24**, recorded by Claude Code from the owner's written message. §1 to §9 above are
unchanged; where they mention K or a class count, this addendum says how it is read.

**Why.** The first registered run stopped in its input checks (§7) before any floor was computed. The hosted `faced` files hold
eight labels (0 to 3 and 5 to 8, never 4, in 19217 rows); `open-eeg-bench` 0.6.0 configures nine. Seen while finding the cause:
the total number of windows per label of `faced`. Nothing by time, subject or split was seen.

**Rule, the same for all eight datasets**
1. K is the number of distinct labels present in the hosted files at the pinned revision. For `faced` K = 8, so chance is 0.125 and
   the floor must reach 0.145.
2. A difference between the configured number of classes and K is recorded in the output as a fact about the hosted files. It does
   not stop the run.
3. The run still stops before any floor is computed if a label is missing (empty or NaN), if fewer than two labels are present, if
   the test rows hold a label that the training rows do not, or, as in §7, if one of the K labels is absent from the test rows of
   a dataset in §3.

**Unchanged:** V1 and P1 to P4 with their confidence levels, the 0.02 margin, the 95% interval rule, the other stop rules and §8.

**Run.** One new registered Stage A run replaces the stopped one, which produced no result and stays logged in `docs/RUNLOG.md`.

---

## Addendum 2, 2026-12-24: citing `arithmetic_zyma2019`

**Owner-approved by Varun Bajpai, 2026-12-24**, after the registered run, recorded by Claude Code from the owner's written message.

§8 names `bcic2a` as the only example of a floor above chance. The registered run also printed a position floor of 0.833 for each of
the four test subjects of `arithmetic_zyma2019`, for which §3 makes no prediction. It may be cited under these conditions:
- as an **unpredicted, exploratory finding**, with its four test subjects and without an interval;
- with its cause: rest recordings are about 1 minute long and arithmetic recordings about 3 minutes, and each recording has one
  label, so the time since the first window gives the label away;
- with the statement that it does **not** show that any model uses recording duration.

It does not change the outcome under §8: no registered floor on an unseen split, other than the P1 check, was above chance, and floors
stay out of the README headline. The predictions and their scoring are unchanged.

---

## Correction to Addendum 2, 2026-12-24

Written by Claude Code; confirmed by the owner, Varun Bajpai, 2026-12-24. Addendum 2 has the two durations the wrong way round. By the task
names in the file names, all 32 **mental arithmetic** recordings of the training and test subjects last 60 s and their 32 **rest**
recordings last 170 to 185 s (`results/v3/exploratory.json`). The mistake was Claude Code's: it took label 0 for rest without
checking. The floor of 0.833, its cause (recording length gives the label away) and the conditions for citing it are unchanged.

---

> Design, hypotheses, thresholds and analysis decisions: Varun Bajpai. Implementation assisted by Claude Code under the guardrails in
> CLAUDE.md. All numbers generated by scripts in this repository.
