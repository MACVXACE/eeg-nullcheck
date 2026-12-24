# NullCheck (`eeg-nullcheck`)

**Check what a finished EEG/BCI evaluation supports, without retraining anything.** Hand over what you already have: where each
window came from, the split, the predictions and, optionally, the trained model's `predict`. It works for any framework,
including fine-tuned PyTorch, braindecode and OpenEEGBench models, and does not import torch.

| Call | Question |
|---|---|
| `check_split` | Does a test person, session, run or sample also occur in training or validation? |
| `check_predictions` | How certain is the score, with people as the sampling unit? What does the same split give without any EEG? |
| `compare` | Is model A better than model B across test subjects? |
| `check_reliance` | Which frequency bands or channels does the trained model lose accuracy without? |

It refuses to answer when the data cannot support an answer: no interval or p-value below six test subjects, and a list of what was
not checked in every report.

## Install

```sh
pip install eeg-nullcheck
```

Python 3.12 or newer. Needs only numpy, scipy, pandas, scikit-learn and pyyaml.

## Quickstart

Runs as it is:

```python
import numpy as np
import eeg_nullcheck as nc

# One row per window. Made-up ids and labels, no EEG: 10 people, 40 windows of 2 s each, one recording per person.
subject = np.repeat(np.arange(10), 40)
start = np.tile(np.arange(40) * 500, 10)  # first sample of each window in its recording
y = np.tile([0, 1, 1, 0], 100)
w = nc.Windows.from_columns(y=y, subject=subject, recording=subject, start=start, stop=start + 500, sfreq=250)
train, test = np.flatnonzero(subject < 4), np.flatnonzero(subject >= 4)

# Before training: raises if a test person or a test sample is also in the training set
nc.check_split(w, {"train": train, "test": test}, claim="cross-subject").raise_for_errors()

# After training: the labels your model gave the test windows. Here: person 4 has 4 errors, person 5 has 5, ...
wrong = np.tile(np.arange(40), 6) < subject[test]
y_pred = np.where(wrong, 1 - y[test], y[test])
print(nc.check_predictions(w, y_pred, train=train, test=test, claim="cross-subject", y_true=y[test]))

# Two models on the same test windows: one difference per person, exact sign-flip p
other = np.where(np.tile(np.arange(40), 6) < 10, 1 - y[test], y[test])  # 10 errors for everyone
print(nc.compare(w, y_pred, other, test=test, claim="cross-subject", y_true=y[test]))
```

It prints:

```text
NullCheck, claim: cross-subject
E1 info: balanced accuracy 0.838 [0.804, 0.871], pooled over 240 windows from 6 test subjects
F1 info: group floor: this split lets a model reach 0.500 without EEG (the most common training label of the window's recording, else of its subject; applies to 0% of test windows). Score minus floor: +0.338 [+0.304, +0.371]
F2 info: position floor: this split lets a model reach 0.575 without EEG (a depth-3 tree on the time since the first window of the recording). Score minus floor: +0.263 [+0.229, +0.296]
F3 info: neighbour floor: this split lets a model reach 0.500 without EEG (the label of the nearest training window in the same recording; applies to 0% of test windows). Score minus floor: +0.338 [+0.304, +0.371]
No errors found in what was checked.
NullCheck, claim: cross-subject
C1 info: A minus B: +0.088 [+0.054, +0.121] in mean per-subject balanced accuracy (every subject counts once), 6 test subjects, exact sign-flip p = 0.0312
No errors found in what was checked.
Not checked:
  - the split: compare() reads test rows only; use check_split or check_predictions
```

The position floor is above 0.5 here because all ten people have the same label order. A floor says what the split allows, not what
your model did.

### The trained model

`check_reliance` replaces one band or channel group of every test window with that of another real window of the same recording, and
measures the accuracy lost. With a trained PyTorch `model` and the test windows `X_test` (windows, channels, times):

```python
import torch

model.eval()


def predict(x):  # NumPy array in, one class label per window out
    with torch.no_grad():
        return model(torch.from_numpy(x)).argmax(dim=1).numpy()


print(nc.check_reliance(predict, X_test, w, test=test, sfreq=250, ch_names=ch_names,
                        nuisances=[nc.Band(8, 30), nc.Band(55, 95), nc.Channels(["Fz"])]))
```

`Windows.from_braindecode(dataset)` and `Windows.from_mne(epochs, recording=...)` read the window table from your objects. Complete
runs on real recordings: [`examples/braindecode_audit.py`](https://github.com/MACVXACE/eeg-nullcheck/blob/v3.0.0/examples/braindecode_audit.py) and
[`examples/openeegbench_audit.py`](https://github.com/MACVXACE/eeg-nullcheck/blob/v3.0.0/examples/openeegbench_audit.py), which audits the
very model and predictions that OpenEEGBench's `Experiment.run()` scored.

### Reading the results

- `check_predictions` pools windows, so a subject with more windows counts more. `compare` counts every subject once. The two can
  disagree.
- `report.raise_for_errors()` raises on a broken split, for use in tests. It does not raise for items under "Not checked": read them.
- `report.findings` holds the numbers; `report.to_json()` saves them.

## What it found on eight public benchmark datasets

The configured splits of the eight public OpenEEGBench datasets (`open-eeg-bench` 0.6.0), from metadata alone. This describes the
splits. It does not score any model or paper. `check_split` found no errors.

**Three of the eight test sets have too few people to compare two models.** An exact sign-flip test over subjects cannot reach 0.05
there, however large the difference.

| Dataset | Test subjects | Smallest possible p | Detectable difference (SD) | Test windows `check_reliance` can use |
|---|---|---|---|---|
| `chbmit` | 2 | 0.5 | 11.5 | 136 of 2,140 |
| `bcic2a` | 3 | 0.25 | 3.3 | 1,728 of 1,728 |
| `arithmetic_zyma2019` | 4 | 0.125 | 2.1 | 0 of 192 |
| `isruc_sleep` | 10 | 0.00195 | 1.0 | 8,803 of 8,803 |
| `bcic2020_3` | 15 | < 0.001 | 0.78 | 750 of 750 |
| `physionet` | 20 | < 0.001 | 0.66 | 1,767 of 1,767 |
| `faced` | 23 | < 0.001 | 0.61 | 3,588 of 3,588 |
| `mdd_mumtaz2016` | 28 | < 0.001 | 0.55 | 0 of 6,443 |

Smallest possible p: two-sided exact sign-flip test. Detectable difference: paired t-test, 80% power at 0.05, in standard deviations
of the per-subject differences. `check_reliance` needs recordings with more than one label.

**A label mismatch.** `faced` is configured with 9 classes. The hosted files have 8: label 4 does not occur in any of the 19,217
windows.

### Pre-registered floors

The predictions were [signed before the run](https://github.com/MACVXACE/eeg-nullcheck/blob/v3.0.0/docs/V3_PREREG.md).
"Above chance" needs a 95% interval above chance and a margin of at least 0.02. A first run stopped on the `faced` mismatch before it
computed any floor; a signed addendum then fixed chance as one over the number of labels present.

| ID | Dataset (test subjects) | Floor | Score [95% interval] | Chance | Margin | Predicted | Prediction |
|---|---|---|---|---|---|---|---|
| V1 | `bcic2020_3` (15) | group, position, neighbour (each) | 0.200 [0.200, 0.200] | 0.200 | 0.000 | above | **wrong** |
| P1 | `isruc_sleep` (10) | position | 0.329 [0.296, 0.364] | 0.200 | +0.129 | above | right |
| P2 | `physionet` (20) | position | 0.246 [0.230, 0.261] | 0.250 | −0.004 | not above | right |
| P3 | `faced` (23) | position | 0.138 [0.130, 0.148] | 0.125 | +0.013 | not above | right |
| P4 | `mdd_mumtaz2016` (28) | position | 0.512 [0.500, 0.522] | 0.500 | +0.012 | not above | right |

- **No floor on these unseen splits was above chance, except the positive control P1.** Sleep stage follows time of night, so P1 only
  shows that the position floor can find a known effect.
- **`faced` and `mdd_mumtaz2016` are not at chance.** Their intervals lie just above it (lower ends 0.1301 and 0.5002), within the
  registered margin.
- **V1 was a weak test.** The last test window starts 152 s into the recording and the last training window at 929 s, so the fitted rule
  gave every test window one label. Fitted on the test period alone, in an exploratory check, it reached 0.208, still within the margin.

The other three datasets have too few test subjects for an interval, so no prediction was made. Their position floors are all higher than
chance, as description only:
- `bcic2a`, 0.355 with chance at 0.250 and 3 test subjects: **observed before registration.** 30 of its 36 test recordings repeat the
  cue order of a training recording.
- `arithmetic_zyma2019`, 0.833 with chance at 0.500 for each of the 4 test subjects: **exploratory, not predicted.** Mental arithmetic
  recordings last 1 minute and rest recordings about 3 minutes, so time in the recording gives the label away. This does not show that any
  model uses recording duration.
- `chbmit`, 0.690 with chance at 0.500 and 2 test subjects: not predicted, and the cause was not investigated.

## What a small trained network loses accuracy without

ShallowFBCSPNet on local BNCI2014_001 recordings (four-class motor imagery, unseen subjects), trained briefly to show the calls. Not a
benchmark of the network.

| | braindecode example, 6 test subjects | OpenEEGBench example, 3 test subjects |
|---|---|---|
| Balanced accuracy (chance 0.250) | 0.458 [0.403, 0.509] | 0.489 |
| Position floor | 0.374 | 0.355 |
| Drop, whole window swapped | 0.209 [0.152, 0.263] | 0.238 |
| Drop, 8–30 Hz swapped | 0.136 [0.069, 0.205] | 0.178 |
| Drop, 55–95 Hz swapped | −0.000 [−0.003, 0.002]: no drop detected | −0.001 |

All numbers come from [`results/v3/`](https://github.com/MACVXACE/eeg-nullcheck/tree/v3.0.0/results/v3), and a test compares this page with those files.

## Limits

- **Provenance is what you declare.** A wrong subject column gives a wrong answer. Leakage from before the windows were cut, such as
  normalising a whole recording or pretraining on the test set, cannot be seen.
- **"No drop detected" is not "not used".** Other components may carry the same information.
- **Small band drops are not called reliance.** The limit is 0.01, because swapping one band leaks a little into others.
- **Band drops read slightly low.** The swap fades in and out at the window edges. In the controls, decoders that see only the swapped
  band lost 89% to 94% of their whole-window drop.
- **Evidence for high bands is thin.** Their positive control rests on one dataset and a decoder at 0.528 balanced accuracy, with chance
  at 0.500.
- **Bands need windows of about 2 s or longer.** On shorter ones most bands are refused, because the swap disturbs other frequencies.
- **Intervals near six subjects are optimistic**, as percentile bootstrap intervals are.
- **Little of this is new.** Split checks exist (`leakfence`, `splittrace`, `leakproof`), and `check_reliance` is a form of permutation
  importance.

Details: [`docs/LIMITATIONS.md`](https://github.com/MACVXACE/eeg-nullcheck/blob/v3.0.0/docs/LIMITATIONS.md) and
[`docs/PRIOR_ART.md`](https://github.com/MACVXACE/eeg-nullcheck/blob/v3.0.0/docs/PRIOR_ART.md).

## The v2 audit battery

The v2 probes, HTML report and `eeg-nullcheck run|demo|report` commands are unchanged, but now need an extra:

```sh
pip install "eeg-nullcheck[v2]"
```

- Foundation-model shortcut census, preprint: [10.5281/zenodo.25504703](https://doi.org/10.5281/zenodo.25504703)
- v2 documentation and demo results: [README of v2.0.1](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.1/README.md)
- Dataset licences: [`docs/DATA_LICENSES.md`](https://github.com/MACVXACE/eeg-nullcheck/blob/v3.0.0/docs/DATA_LICENSES.md)

## Development

```sh
pip install -e ".[dev]"
pytest -q tests/unit      # tests/realdata needs the downloaded recordings and fails without them
ruff check . && mypy --strict src/
```

BSD-3-Clause.

> Design, hypotheses, thresholds and analysis decisions: Varun Bajpai. Implementation assisted by Claude Code under the guardrails in CLAUDE.md. All numbers generated by scripts in this repository.
