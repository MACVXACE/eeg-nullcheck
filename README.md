# NullCheck (`eeg-nullcheck`)

**Give NullCheck your EEG data, your labels and your scikit-learn pipeline. It runs six confound probes and returns a
single-file HTML report saying, probe by probe, whether a shortcut could explain or inflate your decoding score.**

For BCI and clinical-EEG ML researchers, reviewers and neurotech teams who want to check a model before they make
claims about it.

![Identity panel (P3) from the D-A report: headline 0.901, Identity-Lookup 0.995, chance 0.500](https://raw.githubusercontent.com/MACVXACE/eeg-nullcheck/v2.0.0/reports/demo/ds004504/ts-lr/figures/p3_identity_lookup.png)

*From the D-A demo report (OpenNeuro ds004504, Alzheimer's vs control, `ts-lr`, naive shuffled 5-fold):
the shuffled split scores 0.901. Recognizing the subject and answering with that subject's training label scores
0.995. Full report: [`reports/demo/ds004504/ts-lr/nullcheck-report.html`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/reports/demo/ds004504/ts-lr/nullcheck-report.html)
(JSON: `results/demo/ds004504/ts-lr/nullcheck-report.json`, `headline.score`, `probes.P3.metrics.lookup_accuracy`).*

## The six probes

| Probe | Question |
|---|---|
| P1 Split audit | Does any fold share a subject / session / run that your claim needs held out? |
| P2 Honest re-split | How much does your score drop under a split that matches your claim? |
| P3 Identity-Lookup | Can "recognize the subject, answer with its training label" reach your score? |
| P4 Trial order | Does trial position or within-run label order alone, with no EEG, predict your labels? |
| P5 Pre-stimulus | Can your pipeline decode the label from EEG that ends ≥ 0.2 s before the cue? |
| P6 Non-neural signals | Can EOG, EMG or > 40 Hz EEG alone predict your labels, and do they rival your decoder? |

Each probe returns **RED**, **AMBER**, **GREEN**, **SKIPPED** or **N/A** under verdict rules that were pre-registered
and hash-locked before any demo result existed (`src/eeg_nullcheck/core/locked.yaml`, `eval/LOCK.sha256`, rationale in
[`docs/THRESHOLDS.md`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/docs/THRESHOLDS.md)).

## Install

Python ≥ 3.12. From a clone:

```sh
pip install -r requirements.lock.txt   # the pinned stack the demo results were produced with
pip install -e ".[v2]"                 # the audit battery below; use ".[dev]" for pytest, ruff, mypy
```

## Quickstart: Python API (the universal entry point)

### Your `mne.Epochs`

```python
from eeg_nullcheck import audit, from_epochs, render_html

ds = from_epochs(
    epochs,                 # mne.Epochs with time 0 at the cue; EEG plus optional EOG/EMG channels
    labels="event",         # or a metadata column name, or one label per epoch
    subject="subject",      # metadata column name or one value per epoch
    session="session", run="run",   # optional; enable the cross-session claim and P4 trial order
    line_freq=50,           # required if epochs.info["line_freq"] is None
)
result = audit(ds, estimator=my_pipeline, cv=my_cv)   # estimator=None -> default "ts-lr"; cv=None -> naive 5-fold
result.to_json("nullcheck-report.json")
render_html(result, "nullcheck-report.html")
print(result.summary_state)
```

### Your NumPy arrays

```python
from eeg_nullcheck import audit, from_arrays, render_html

ds = from_arrays(
    X, y, sfreq, ch_names, subject,      # X: (n_epochs, n_eeg, n_times) in volts
    session=session, run=run, trial_index=trial_index,
    aux={"eog": X_eog},                  # optional, same windows as X
    X_pre=X_pre,                         # optional P5 windows, cue + [-1.5, -0.2] s; NaN where unavailable
    line_freq=50,
)
result = audit(ds)
render_html(result, "nullcheck-report.html")
```

Your estimator must be scikit-learn compatible and clonable, take `(n_epochs, n_channels, n_times)` float64 volts at
250 Hz, and accept any `n_times` (P5 uses shorter windows). NullCheck clones it before every fit. Both builders apply
the same epoch-local processing (demean, resample to 250 Hz, line notch). NullCheck never filters continuous data.

Runnable examples on real data (BNCI2014_001 subject 1; download it first, the examples never download):
[`examples/from_epochs.py`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/examples/from_epochs.py), [`examples/from_arrays.py`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/examples/from_arrays.py).

```sh
python examples/from_arrays.py --probes P1 P4 --out /tmp/nc   # quick: no estimator fits
```

## Command line

```sh
eeg-nullcheck run --moabb BNCI2014_001 --classes left_hand,right_hand --subjects 1 2 3 \
                  --estimator ts-lr --out reports/bnci2014_001/
eeg-nullcheck run --bids /data/ds004504 --task eyesclosed --label participants.tsv:Group \
                  --classes A,C --segment 2.0 --estimator psd-lr --out reports/ds004504/
eeg-nullcheck report nullcheck-report.json --out reports/x/   # re-render HTML + figures; computes nothing
eeg-nullcheck demo                                            # the three locked demo configs
```

`--moabb` accepts only the two verified datasets (`BNCI2014_001`, `Lee2019_MI`). `--bids` accepts anything
`mne_bids.read_raw_bids` can read. Errors are numbered (`NC-E001`–`NC-E011`) and never fall back to other data. A
missing or hash-mismatched file stops the run.

## GitHub Action (CI report gate)

[`action.yml`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/action.yml) gates an existing `nullcheck-report.json` in CI. It does not run an audit, because CI has no
data. Pin it to a commit of this repository:

```yaml
- uses: <owner>/eeg-nullcheck@<commit-sha>
  with:
    report: reports/my-run/nullcheck-report.json
    fail-on: RED          # or AMBER; default RED
```

- **Oracle check:** the report's `oracle.locked_config_sha256` must equal the `src/eeg_nullcheck/core/locked.yaml`
  entry of `eval/LOCK.sha256` at the pinned ref. A report made under edited thresholds is rejected.
- **Exit codes:**
  - `0`: `summary_state` is below `fail-on`;
  - `1`: `summary_state` is at or above `fail-on`;
  - `2`: report rejected. Causes: a missing or malformed report, an oracle hash mismatch, a `summary_state` other than
    GREEN/AMBER/RED (SKIPPED and N/A never count as GREEN), or a `fail-on` other than RED/AMBER.
- Inputs reach the script only through environment variables. The script uses only the Python standard library and
  needs `python3` on the runner. Nothing is installed.

## Upstream RFC drafts (not submitted)

Two draft outlines, not yet submitted upstream:
- [`docs/rfc/braindecode_training_data.md`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.1/docs/rfc/braindecode_training_data.md): machine-readable training data on
  braindecode model cards;
- [`docs/rfc/moabb_evaluation_hook.md`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.1/docs/rfc/moabb_evaluation_hook.md): split visibility and accession semantics in
  MOABB.

Each one lists the format and provenance gaps P7 and P1/P2 ran into in this repository.

## Reproduce the demos

```sh
python scripts/download.py --datasets bnci2014_001
python scripts/download.py --datasets lee2019 --subjects 1 2 3 4 5 6 7 8 9 10
openneuro-py download --dataset ds004504 --tag 1.0.9 --target-dir ~/data/ds004504 --exclude derivatives
git diff --exit-code data/MANIFEST.sha256   # must be empty: your files match the committed SHA-256 manifest
eeg-nullcheck demo
```

`eeg-nullcheck demo` runs `configs/demo/*.yaml` (3 datasets × 2 estimators) into `reports/demo/<dataset>/<estimator>/`,
copies each report JSON and `provenance.json` to `results/demo/`, and writes `results/provenance.json`, the index with
each file's SHA-256, git SHA, package versions and command line. On an 8 GB Mac with one job this took about 12 hours,
mostly D-A (`results/demo/ds004504_day8.log`, `results/demo/day8_db_dc.log`).

### Demo results (committed; default pipelines, naive shuffled 5-fold user split)

| Run (`results/demo/…/nullcheck-report.json`) | Headline | Honest | Gap pp [CI] | P1 | P2 | P3 | P4 | P5 | P6 |
|---|---|---|---|---|---|---|---|---|---|
| D-A `ds004504/psd-lr` | 0.833 | 0.711 | 12.2 [9.6, 14.8] | RED | RED | RED | SKIPPED | SKIPPED | GREEN |
| D-A `ds004504/ts-lr` | 0.901 | 0.727 | 17.4 [12.4, 22.7] | RED | RED | RED | SKIPPED | SKIPPED | GREEN |
| D-B `bnci2014_001/psd-lr` | 0.590 | 0.556 | 3.5 [−3.8, 8.7] | RED | GREEN | N/A | GREEN | GREEN | AMBER |
| D-B `bnci2014_001/ts-lr` | 0.691 | 0.694 | −0.3 [−1.7, 6.9] | RED | GREEN | N/A | GREEN | GREEN | AMBER |
| D-C `lee2019_mi/psd-lr` | 0.633 | 0.623 | 1.0 [−2.6, 5.8] | RED | GREEN | N/A | AMBER | SKIPPED | AMBER |
| D-C `lee2019_mi/ts-lr` | 0.704 | 0.640 | 6.4 [0.1, 13.5] | RED | AMBER | N/A | AMBER | GREEN | AMBER |

(`headline.score`, `honest.honest`, `honest.gap_pp`, `honest.gap_ci_pp`, `probes.P1–P6.verdict.state`.) P1 is RED on
every run because a shuffled split shares the units each claim needs held out. That describes the split, not a
shortcut. The pre-registered hypotheses H1–H3 held. The write-up, with H4–H5, is in
[`docs/TECHNICAL_NOTE.md`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/docs/TECHNICAL_NOTE.md).

## Foundation-model shortcut census (NC-V2-001)

Preprint: [10.5281/zenodo.25504703](https://doi.org/10.5281/zenodo.25504703) (`paper/main.pdf`).

The census audits frozen embeddings from six `braindecode/` foundation-model checkpoints on the three demo datasets.
Each embedding is mean-pooled and read out with `StandardScaler` plus the locked `LogisticRegression`. The audit uses
the same locked P1–P6 oracle and user split as the demo, next to `ts-lr` and `psd-lr`. Two context panels sit beside the
locked states and never change `summary_state`:
- P7, a model-card pretraining-data check;
- ESFR = (FM subject-ID accuracy − chance) / (log-PSD subject-ID accuracy − chance).

Roster, settings and exploratory hypotheses FH1–FH4 were signed before any FM score existed, in
[`docs/V2_PREREG_PACKET.md`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/docs/V2_PREREG_PACKET.md) (SHA-256
`1388c0cf74958a72775aa01592c29a8b556e64bc6fbd57fc8d5463c3afa50ac6`). FH1–FH4 are reported as values only. Full matrix:
[`results/census/census.md`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/results/census/census.md). Every value is in
[`results/census/census.json`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/results/census/census.json), copied from
`results/census/units/*/*/nullcheck-report.json`.

![shortcut_tax_pp (P2 naive headline − honest, pp, paired CI) per estimator on D-A, D-B and D-C, with each model's P7 state](https://raw.githubusercontent.com/MACVXACE/eeg-nullcheck/v2.0.0/results/census/census.svg)

- **Classical parity (Rule 6).** The census re-ran `ts-lr` and `psd-lr` on all three datasets. All six unit reports
  match their v1.0 demo reports, with 0 differences in 23,713 compared values (`census.json` `consistency`).
- **D-A `ds004504` (cross-subject, 65 subjects).** Four FMs score above chance (headline 0.697–0.798):
  - `shortcut_tax_pp` is 9.4–11.0. P2 is RED for `eegpt-pretrained` and `STEEGFormer-base`, AMBER for
    `cbramod-pretrained` and `labram-pretrained`.
  - P3 is RED for all four, with 65-way subject-ID accuracy 0.501–0.744 (chance 0.015).
  - Their honest scores (0.599–0.688) are below `psd-lr` (0.711) and `ts-lr` (0.727). The classical decoders' own tax
    is larger: 12.2 (`psd-lr`) and 17.4 (`ts-lr`).
  - `signal-jepa` is near chance (headline 0.533). Its P3 is N/A.
- **D-B `BNCI2014_001` and D-C `Lee2019_MI` (cross-session, per-subject fits).**
  - All five audited FMs have headlines of 0.497–0.541 on these two-class tasks (chance 0.500), with
    `shortcut_tax_pp` from −3.8 to 2.6. With so little task signal, a near-zero tax does not show an absence of
    shortcuts. The near-chance guard (NC-13) sets P5 and P6 to N/A in these rows.
  - In the pooled P3 diagnostic (owner Q6), ESFR is 0.552–0.937 for `cbramod-pretrained`, `eegpt-pretrained`,
    `labram-pretrained` and `STEEGFormer-base`: a linear readout recovers subject identity from these embeddings while
    the task stays near chance.
  - `signal-jepa`'s ESFR is 0.127–0.132 across all three datasets: its subject-ID accuracy is above chance, but far
    below the log-PSD reference.
- **Not evaluated.**
  - `mirepnet-pretrained` is SKIPPED (channel map) on all three datasets: 30, 24 and 9 of its 45 template channels are
    missing from D-A, D-B and D-C, and no channel is interpolated (owner Q15).
  - FH1 (tax of P7-RED vs P7-GREEN FMs) is not informative: D-A has no P7-RED FM, and on D-B and D-C every compared FM
    is near chance. P7 is RED for `STEEGFormer-base` on D-B and for `signal-jepa` and `mirepnet-pretrained` on D-C.
- `summary_state` is RED in all 21 audited rows. As in the demo, P1 is RED for the shuffled user split.

## What the verdicts do not mean (non-claims, SPEC §1)

- **GREEN** means "these six probes did not detect a shortcut." It does **not** mean the result is valid.
- **RED** means "a shortcut can explain or inflate this score under this evaluation." It does **not** mean misconduct, and it does not prove the decoder actually used the shortcut.
- P6 measures **non-neural shortcut sensitivity**:
  - High-band (>40 Hz) scalp EEG mixes muscle activity with neural gamma.
  - EOG mixes eye movement with frontal EEG.
  - NullCheck never claims any band or channel is purely muscle or purely ocular.
- NullCheck does not evaluate, name or score any published paper. Demo results are produced by NullCheck's own default pipelines on public data.
- All probe results are **lower bounds** on confounding. Shortcuts not covered by P1–P6 can exist.

Foundation-model census, P7 and ESFR (verbatim from [`results/census/census.md`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/results/census/census.md)):

- P7 GREEN means the target dataset is not in this model card's declared training data. It does not mean these weights never saw it: a dataset missing from a card is not proof of absence.
- P7 RED means the card declares the target dataset, or a corpus containing it, in the data that shaped these weights. It does not show that a downstream score is invalid, and it does not name or score any paper.
- P7 reads only the card's `datasets:` list and its braindecode training-data table. Subject-, session- and validation-level notes are printed verbatim and never change the verdict.
- Context only (owner Q7): no threshold and no verdict. ESFR compares how much subject identity a linear model reads from the frozen embedding versus from log-PSD features under the same split; it does not say that the embedding encodes identity for any other model or task.

## Limitations

Full list, each grounded in the measured demo numbers: [`docs/LIMITATIONS.md`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/docs/LIMITATIONS.md). In short:

- **Small N (FM1).** Wide CIs and coarse permutation p. The minimum p is 1/201 for estimator probes and 1/1001 for P3
  lookup and P4. Several demo p-values sit at that floor.
- **Anticipation (FM2).** A P5 positive can come from legitimate anticipation when cue order is predictable. P4 is
  shown next to P5.
- **P6 is not source attribution (FM3).** EOG contains frontal EEG; > 40 Hz EEG contains neural gamma.
- **Non-stationarity (FM4).** A P2 gap can come from genuine drift across sessions or subjects, not leakage.
- **Fallback identity features (FM5).** For non-Pipeline estimators, P3 falls back to `psd-lr` features, and says so.
- **Provider-side filtering (FM6).** A provider may have filtered acausally before release. NullCheck's own processing
  is epoch-local, with a 0.2 s guard before the cue. It cannot verify the filtering history of user-supplied epochs.
- **Class imbalance (FM7).** Balanced accuracy is used everywhere.
- **Observed:** on D-C, `psd-lr` raised on the pre-cue windows ("non-positive PSD value"), so P5 is SKIPPED for that
  run. A full demo takes about 12 hours on an 8 GB laptop.
- **Out of scope for v1.0:** deep-learning estimators in the demo, MOABB datasets beyond the two verified ones,
  continuous-data preprocessing, GPU, web UI.

## How NullCheck relates to prior work

NullCheck builds on existing work. It is not the first leakage detector. Generic leakage auditing exists:
`leakproof` covers group overlap and leaky-vs-safe re-evaluation (what P1 and P2 do). The subject-identity shortcut in
single-label-per-subject EEG tasks is published (Wang et al., arXiv 2410.03057); P3's Identity-Lookup operationalizes
it. NullCheck's contribution is one EEG-native battery run against your own pipeline, pre-registered hash-locked
verdicts, and a single-file report. See [`docs/PRIOR_ART.md`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/docs/PRIOR_ART.md).

## Dataset licences

NullCheck redistributes no raw or derivative data. Reports contain summary statistics only.

| ID | Dataset | Access | Licence |
|---|---|---|---|
| D-A | Miltiadous et al. 2023, OpenNeuro ds004504, snapshot 1.0.9 | `openneuro-py`, raw only | CC0 |
| D-B | BNCI2014_001 (BCI Competition IV 2a) | MOABB 1.7.2 | CC-BY-ND-4.0 (per MOABB metadata) |
| D-C | Lee et al. 2019 (OpenBMI), `Lee2019_MI`, subjects 1–10 | MOABB 1.7.2 (GigaDB `.mat` files) | CC0-1.0 (DataCite, DOI 10.5524/100542) |

Details and caveats: [`docs/DATA_LICENSES.md`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/docs/DATA_LICENSES.md).

## Development

```sh
pip install -e ".[dev]"
pytest -q                 # tests/realdata needs the downloaded data and fails (never skips) without it
ruff check src tests scripts examples
mypy --strict src/
```

CI (`.github/workflows/ci.yml`) runs the data-free checks: unit tests, the AST no-synthetic-data gate, the oracle-lock
hash test, ruff and mypy. The real-data suite (determinism, split hygiene, P5 index guard, NC-E001–E011 on real files,
sanity gates S1–S6) runs on the data machine. Its output is recorded in the gate packets in `docs/`.

Licence: BSD-3-Clause.

## AI-assistance disclosure

> Design, hypotheses, thresholds and analysis decisions: Varun Bajpai. Implementation assisted by Claude Code under the guardrails in CLAUDE.md. All numbers generated by scripts in this repository.
