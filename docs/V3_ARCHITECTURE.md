# V3 architecture: NullCheck as an evaluation-integrity library for EEG decoders

**Status:** 2026-12-24, branch `v3-product-pivot`. Ticket `NC-V3-001` approved for M1–M5 with a stop at each gate (§7).
M1 to M4 are approved. M5: Stage A has run as registered in `docs/V3_PREREG.md`, which replaces the hypotheses, Stage B and the kill
rule of §4. Results: `results/v3/`.

**Evidence labels**
- *Read:* checked in this repo, or in the source of the installed package named.
- *Scratch check:* run once on real data outside the repo. Reported in words only, because CLAUDE.md §6 allows metrics
  only from committed scripts.
- `[UNVERIFIED]`: not checked.

Upstream source read: `open-eeg-bench` 0.6.0, `braindecode` 2.1.0, `neuralbench` 0.5.0, `skorch` 1.4.0 and
`moabb` 1.7.2, all from PyPI. After owner approval on 2026-12-24, GitHub repositories and Hugging Face dataset metadata
were read too; sources are in `docs/PRIOR_ART.md`.

---

## 0. Diagnosis

### Worth keeping

| Asset | Where | Why |
|---|---|---|
| Keyed, reproducible RNG and subject bootstrap | `core/stats.py` | Correct, tested, needs only NumPy |
| Per-subject count tables | `probes/scoring.py` | Makes subject-level bootstrap of balanced accuracy cheap |
| "Not checked is never a pass" | `core/verdicts.py` | Most leakage tools lack this |
| Real-data-only tests, AST gate, hash lock | `tests/`, `eval/` | Real credibility. Keep as is |

### What traps it

1. **It audits its own pipeline, not the user's evaluation.** `audit()` clones an sklearn estimator and refits it. A
   LoRA run on a GPU cannot be cloned and refitted 200 times. The result people care about already exists, and v2 has no
   way to accept it. **This is the core flaw; most of the others follow from it.**
2. **It shows that a shortcut is available, not that the model uses it.** The README says so itself: RED "does not prove
   the decoder actually used the shortcut". P3, P6 and ESFR all train a *second* model. A user cannot act on that.
3. **RED is not informative by default.** The default split makes P1 RED, so all 6 demo runs and all 21 audited census
   rows are RED (`docs/LIMITATIONS.md` L2, `results/census/census.md`).
4. **Cost is in the wrong place.** On ds004504 `ts-lr`, the headline fit took 75.5 s and P6 took 23,421.0 s
   (`results/demo/ds004504/ts-lr/nullcheck-report.json`, `headline.runtime_s`, `probes.P6.runtime_s`).
5. **Predictions are thrown away.** The report JSON has per-subject scores but no per-window predictions, so nothing can
   be re-analysed or compared with another model.
6. **It is hard to install beside anything else.** `moabb==1.7.2` is a hard runtime pin, and `import eeg_nullcheck`
   loads MOABB, MNE, pyRiemann and matplotlib (about 4 s here). The locked `LogisticRegression(C=…)` already warns on
   scikit-learn 1.10 that `C` is removed in 1.14.
7. **The input contract is narrow.** 250 Hz float64 volts, one fixed pre-cue window, two MOABB datasets.

---

## 1. The core bet

**NullCheck v3 takes the evaluation you already ran (window provenance, split indices, predictions and, optionally, a
`predict` function) and answers four questions without retraining anything: did any test sample reach training; what would
a model that never sees EEG score on this exact split; does the test set contain enough independent subjects to support
the claim; and which part of the signal does this trained model lose accuracy without?** It works the same for a LoRA
fine-tune, an EEGNet or an sklearn pipeline, because it never needs to know what the model is.

### Why this gap is real (read in upstream source)

- **OpenEEGBench keeps one number per run.** `Experiment.run()` computes `learner.predict(test_set)`, reduces it to
  `test_balanced_accuracy` (or `test_r2`) and drops the predictions. No subject-level uncertainty is returned.
- **Four of its 12 default test splits hold at most 4 subjects:** `chbmit` 2, `bcic2a` 3, `arithmetic_zyma2019` 4,
  `seed_vig` 4. A two-sided exact sign-flip test over n subjects cannot go below 2/2ⁿ, which is 0.5, 0.25, 0.125 and
  0.125. So that test cannot reach 0.05 there, however large the gap between two models.
  More seeds do not help: they vary the head, not the people. Four more splits (`bcic2020_3`, `seed_v`, `tuab`, `tuev`)
  do not state subject counts in the config.
- **NeuralBench handles the group-prior problem with an extra metric.** `metric_configs.py` adds a per-recording metric
  because "pooled over groups, recognizing the group beats chance without decoding anything".
- **MOABB** scores inside `_evaluate_fold` and returns scores and counts, not predictions or indices.

These projects own running benchmarks. None of the three takes a finished evaluation and checks
what it supports.

---

## 2. Candidates and kill round

**PI** = sceptical BCI PI. **Eng** = sceptical neurotech staff engineer.

| # | Direction | PI | Eng | Outcome |
|---|---|---|---|---|
| A | **Shortcut leaderboard** on OpenEEGBench, across fine-tuning strategies | "One paper, and stale at the next model release." | "I don't deploy leaderboards." | **Killed as a product.** Survives as the proof experiment (§4) |
| B | **Representation-shift engine:** subject-ID decodability before and after fine-tuning | "Decodable is not the same as used. That is ESFR's flaw again." | "White-box hooks per architecture. Will break." | **Killed.** Repeats flaw 2 |
| C | **Clinical shift and artifact-failure profiler** | "Validated against which deployment?" | "I'd want this, but not from someone without deployment data." | **Killed.** No ground truth we can get, so any claim would be unsupported |
| D | **Verification layer or CI badge** for papers and competitions | "Self-reported JSON proves nothing." | "One more YAML file. No." | **Killed.** `action.yml` already does this. `raise_for_errors()` in pytest covers the useful part |
| E | **Upstream only:** put everything in braindecode or MOABB | "Fine, but then what is your project?" | "I'd use it if merged." | **Killed as the product, kept as distribution:** small PRs, such as returning predictions |
| F | **Split linter** | "`leakproof`, `leakfence` and `splittrace` already do it." | "Useful for a day." | **Killed alone.** Becomes the first check in G |
| G | **Evaluation-integrity library** on finished evaluations | "Isn't each check 20 lines?" | "Does it take my PyTorch output, run fast, and name the bad rows?" | **Winner**, with the limits below |

**The strongest objection to G stands in part.** Each check alone *is* short, and split overlap is not new
(`docs/PRIOR_ART.md`: `leakproof`, `leakfence` and `splittrace` all cover group and interval overlap, and `leakfence`
takes the same inputs as `check_split`). The value has to come from three things a short
script does not give:

1. **One provenance table** feeds every check, so the floor, the uncertainty and the model all use the same rows.
2. **Reliance testing with built-in controls.** The obvious implementation is wrong. In a scratch check on BNCI2014_001
   subject 1, swapping content above 65 Hz with a plain FFT mask changed predictions of a 1–40 Hz decoder that should not
   care. I first blamed filter roll-off; that was wrong. The cause was transients at the epoch edges. Removing the edge
   jump and tapering made nearly all predictions stable again. A 20-line script would have reported a false shortcut.
3. **Refusing to answer** when the data cannot support an answer.

If M3 cannot pass its controls (§6), point 2 falls and this should ship as a small utility, not be promoted as more.
M1 alone is not novel and must not be announced as if it were.

PhysioTRACE (arXiv 2609.34466) already tests whether a head *relies on* provenance, rather than whether provenance is
decodable. So "reliance, not availability" is not a new idea either. What M3 would add is the object tested: input-level
components (a band, a channel group) of the user's own trained model, with no embeddings and no refitted head.

---

## 3. System architecture

### 3.1 Modules

```
src/eeg_nullcheck/
  __init__.py       CHANGED  lazy exports (PEP 562); v2 names still work
  windows.py        NEW      Windows: the provenance table, plus adapters from_columns / from_mne / from_braindecode
  split.py          NEW      check_split()        no model, no predictions
  floor.py          NEW      no-EEG baselines fitted on training rows only
  evaluate.py       NEW      check_predictions(), compare()
  reliance.py       NEW      check_reliance(), Band, Channels
  findings.py       NEW      Finding, Report (text, JSON, raise_for_errors)
  core/ probes/ container.py pipelines.py                  LOCKED, not moved, not edited
  fm/ builders/ report/ api.py cli.py                      v2, unchanged; loaded only when used
```

- New files stay out of `core/` and `probes/`, because the lock test fails on any unlisted file there.
- About 930 source lines in the six new modules after the M5 audit (first target: 700). No new CLI command, HTML report, config file or plugin system in v3.0.

**Dependencies**

| Install | Contents |
|---|---|
| `eeg-nullcheck` | numpy, scipy, pandas, scikit-learn, pyyaml |
| `eeg-nullcheck[v2]` | adds mne, mne-bids, `moabb==1.7.2`, pyriemann, matplotlib, `scikit-learn<1.14` |

- No torch, skorch or braindecode dependency, even as an extra. Adapters use the objects the user passes in.
- Using a v2 name or CLI command without the extra raises `MissingExtra` (NC-E018, an `ImportError`) with the text
  `pip install "eeg-nullcheck[v2]"`. This breaks plain
  `pip install eeg-nullcheck` for v2 users, which is why the version is 3.0.0.
- Python stays at ≥ 3.12.

### 3.2 Public API

```python
import eeg_nullcheck as nc

# 1. Provenance: one row per window.
w = nc.Windows.from_braindecode(windows_dataset)      # BaseConcatDataset.get_metadata()
w = nc.Windows.from_mne(epochs, recording="file", subject="subject")
w = nc.Windows.from_columns(y=y, subject=..., recording=..., start=..., stop=..., session=..., run=...)

# 2. Before training: seconds, no GPU.
nc.check_split(w, {"train": tr, "val": va, "test": te}, claim="cross-subject").raise_for_errors()

# 3. After training: any framework.
report = nc.check_predictions(w, y_pred, train=tr, test=te, claim="cross-subject")
delta  = nc.compare(w, y_pred_lora, y_pred_frozen, test=te, claim="cross-subject")

# 4. The trained model itself. predict: (n, channels, times) array -> class labels.
nc.check_reliance(net.predict, X_test, w, test=te, sfreq=200,
                  nuisances=[nc.Band(65, 95), nc.Channels(["Fp1", "Fp2"])])
```

`y_pred` is aligned to `test`. For cross-validation, pass lists of folds.

**`Windows` columns**

| Column | Required | Meaning |
|---|---|---|
| `y`, `subject`, `recording` | yes | `recording` identifies one continuous sample axis |
| `start`, `stop` | no | Half-open sample interval in that recording |
| `session`, `run` | no | Only needed by the checks that use them |

A missing `start`/`stop` gives a `not_checked` entry that names them. It never counts as a pass. A claim whose own column
is missing (`cross-session` without `session`) raises, so `raise_for_errors()` cannot let an unchecked claim through.
`sfreq` is optional and only turns gaps into seconds.

Claims: `cross-subject`, `cross-session`, `cross-run`, `within-session`. The last holds out no unit, so only S1 and S4
apply. A recording id used for two subjects, sessions or runs raises, because it would invent overlaps.

**Adapter facts (read)**
- braindecode: despite their names, `i_start_in_trial` and `i_stop_in_trial` are positions in the recording for
  event-based windows, and `get_metadata()` adds `i_dataset`, which identifies the recording. Subset rows come from
  `Subset.indices`. Take metadata from the *full* dataset: `i_dataset` restarts in a derived one.
- MNE: `epochs.events[:, 0]` plus the first time point, at the rate of the original raw (events keep it after decimation).
  `concatenate_epochs` shifts the events of each object it joins. One object per recording is safe. Two objects from one
  recording are not: their overlap cannot be seen, and the adapter cannot detect it.
- MOABB: `paradigm.get_data()` metadata has subject, session and run but no onset. Interval overlap is therefore
  `not_checked`, unless the user requests epochs.

### 3.3 The checks

**`check_split`: facts only, so these are the only errors**

| Code | Condition | Level |
|---|---|---|
| `S1` | A test window shares samples with a train or val window in the same recording | error, lists row pairs |
| `S2` | A unit the claim holds out (subject, session or run) is on both sides | error, lists units |
| `S3` | Val and test share a held-out unit (model selection sees test people) | error |
| `S4` | Smallest train–test gap in seconds within a recording, if none overlap | info; no threshold invented |

`S1` sorts each recording by start and uses a running maximum of stop: exact, and O(n log n). It names one overlapping
train or val row for every affected test row, not every pair. A row used on both sides is found even without `start`/`stop`.

**`check_predictions`**

*No-EEG floors*, fitted on training rows and scored on the same test rows:

| Floor | Rule | Catches |
|---|---|---|
| `group` | The most common training label of the window's recording, else of its subject | Subject-level labels under a leaky split; prevalence differences |
| `position` | Depth-3 tree on time in the recording | Fixed stimulus order; blocked designs |
| `neighbour` | Label of the nearest training window in the same recording | Autocorrelated labels under shuffled windows |

- Windows a rule cannot place get the overall majority label, and the text says what share of test windows it applies to.
- The result is **score − floor** with a paired subject-level interval, not a red/amber threshold.
- Card text: "this split lets a model reach X without EEG". It never says the model did so. Time of night predicting
  sleep stage is physiology, not an error.
- On ds004504's shuffled split the `group` floor is 1.0 by construction (labels constant per subject, every test subject
  seen in training). That gives v2's P3 conclusion with no identity model and no permutations.

`check_predictions` also runs `check_split`, so a leaky split shows up next to the score. `y_true` (optional) verifies that
predictions and rows are in the same order; without it, order is listed as `not_checked`.

If a class is missing from the test windows, or a test class from the training windows, an `E2` finding says so: with one class in the
test set a constant answer scores 1.0.

*Uncertainty:* subjects are the sampling unit for every claim.
- 6 or more test subjects: subject bootstrap interval, plus an exact sign-flip p for `compare()` up to 16 subjects.
- `compare()` estimates the mean over subjects of the difference in balanced accuracy, so each person counts once and the
  p-value and interval describe the same number.
- Percentile bootstrap intervals are too narrow when subjects are few; near the minimum of 6 read them as optimistic.
- Fewer than 6: **no interval and no p-value.** It prints per-subject scores and "n test subjects cannot support a
  population claim". Six is not a tuned threshold: 2/2⁶ = 0.031 is the first value below 0.05.

**`check_reliance`**: does the trained model lose accuracy when one component stops matching the trial?

1. Split each test window into *component* and *rest* (a band, or a channel group).
2. Give each window the component of another real test window **from the same run**. No zeros, noise or generated signal.
3. Report the score drop, averaged over 20 swaps, with a subject-level interval.

Three things always run with it:
- **Whole-window swap.** The score should fall to what the model gets from group-level cues alone. That sets the scale,
  so a drop reads as a share of the usable signal. If this drop is not above 0, no component is judged.
- **Collateral report.** How much the swap disturbed content *outside* the band: the largest ratio of changed to recorded
  amplitude over channels and 4 Hz slices, measured without a window so that edges count. Above 0.12 the result is
  `not_checked`. In practice narrow bands need windows of about 2 s; most bands are refused on 1 s windows.
- **Resolution.** A band drop below 0.01 is never called reliance, even if its interval excludes 0: a little of any band
  leaks into the others. Channel swaps leak nothing and have no such floor. The floor was locked at the end of M3 Stage 0,
  before any M4 or M5 result, and the raw drop and interval are always reported.
- **Applicability test.** The swap unit is the recording. If labels are constant within it, as in resting-state diagnosis, a swap
  cannot change anything. The answer is `not_checked`, never "no reliance".
- **Evaluation-mode test.** All windows are predicted twice with different batching. If more than 1% of labels change
  (dropout, batch statistics), it raises.

The taper (10% of the window at each end) and the limit were chosen on BNCI2014_001 subjects 1–3. The controls use subjects
4–9 and Lee2019_MI. The taper keeps a little of each trial's own band, so band drops read slightly low.

Evidence for high bands is thin: the 50–95 Hz positive control rests on Lee2019_MI alone, with a decoder at 0.528 balanced
accuracy (`results/v3/stage0/Lee2019_MI.json`). On BNCI2014_001 that decoder had no usable signal.

### 3.4 Reuse without breaking v2

- v3 imports `core.stats` (`make_rng`, `derive_int_seed`, `subject_bootstrap`, `permute_labels_within_run`) and
  `probes.scoring`. It does not import `pipelines.py`, which carries the deprecated `C=` argument.
- Swap donors come from `permute_labels_within_run` applied to row indices, so v3 adds no RNG call site and needs no
  allowlist edit (checked: the permutation stays within each run). See §7, decision 5.
- Published v2 results reproduce from tag `v2.0.0`. A version bump also changes v2 cache keys, so old caches are
  recomputed, not reused.

---

## 4. The proof: what can a live fine-tuning benchmark actually resolve?

Run NullCheck on evaluations that people really use: OpenEEGBench's default splits and its own training code.

**Stage 0: does the instrument work? (local real data; blocking)**

| Control | Known answer |
|---|---|
| Overlapping windows cut from real D-B recordings, shuffled split | `S1` equals a brute-force pairwise comparison |
| 1–40 Hz decoder, high-band swap | No reliance |
| Decoder fed only one band, same swap | Falls to the whole-window level (at least 80% of that drop) |
| Swap of EOG channels the model never receives | Drop is exactly 0 |
| ds004504, v1 naive folds | `group` floor = 1.0 |

**Stage A: splits (metadata only, no GPU).** Public OpenEEGBench datasets only (owner decision, 2026-12-24). For each: `check_split`, number of test
subjects, and the three floors.

**Stage B: trained models (one GPU). Deferred by the owner on 2026-12-24; not part of v3.0.** One pretrained backbone; `frozen`, `lora` and `full_finetune`; 3 seeds; on
`physionet` (20 test subjects) and `bcic2a` (3 test subjects). Uses OpenEEGBench's own build and training steps, keeping
the predictions. Two questions:
1. Does the ranking of strategies hold across *subjects*, or only across seeds?
2. Does fine-tuning change what the model relies on, compared with the frozen probe?

**First draft of the hypotheses. V2 and V3 were dropped with Stage B; the registered ones are in `docs/V3_PREREG.md` §3**

| ID | Hypothesis | Fails if |
|---|---|---|
| V1 | At least one split that is not by subject has a floor above chance | All floors are at chance |
| V2 | On `bcic2a`, at least one strategy ranking changes from one test subject to another | The ranking is the same for all 3 |
| V3 | On `physionet`, reliance on at least one nuisance differs between `frozen` and `full_finetune` | Every interval includes 0 |

For V1, `bcic2020_3` (split by `run`) is the only public default dataset whose configured split is not by subject. V1 therefore
rests on that one dataset, and `docs/V3_PREREG.md` must say so. Stage A's primary proof is therefore the test-set size
finding across all accessible datasets: how many test subjects each split has and what a subject-level comparison can resolve
(owner decision, 2026-12-24).

**What M4 found that `docs/V3_PREREG.md` must settle**
- *Window length is no obstacle.* All eight public datasets have windows of 3 s or more
  (`results/v3/openeegbench_windows.json`). `tuab`, `tuev`, `seed-v` and `seed-vig` are not public.
- *Labels are, for some.* `check_reliance` does not apply to `arithmetic_zyma2019` and `mdd_mumtaz2016`, where every test
  recording has one label. On `chbmit` it covers only 136 of 2140 test windows, from one subject.
- *Test subjects.* `bcic2a` (3), `arithmetic_zyma2019` (4) and `chbmit` (2) have fewer than the 6 an interval needs. The other
  five have 10 to 28.
- *Shared cue order.* On `bcic2a` most subjects saw the same cues at the same times, so the position floor is above chance across
  subjects (`BLOCKED.md`, 2026-12-24). It is known already, so it cannot be registered as a prediction.
- *Stage B needs an owner decision.* It needs the signals in `dataset.zarr/`, which CLAUDE.md §9 forbids, plus pretrained weights
  and a GPU. Without that, reliance can only be shown on local recordings.

**Kill rule (first draft, replaced by `docs/V3_PREREG.md` §8).** If V1, V2 and V3 all fail, publish that, ship M1–M2 as a small utility and stop promoting the rest.

**Why anyone would care.** Choosing LoRA or full fine-tuning costs labs real GPU time. "This benchmark can or cannot
tell them apart, and here is the test set that would" is useful to its maintainers and its users. Results go to the
maintainers first, as a constructive issue plus a small PR that returns predictions.

---

## 5. Failure modes and the test that covers each

| Risk | Defence | Test or invariant |
|---|---|---|
| Overlap check misses or invents pairs | Exact interval sweep | Equals brute force on real metadata, including mixed window lengths and touching windows |
| Wrong recording key hides overlap | `recording` is mandatory; adapters build it | Two real runs with identical sample numbers give no overlap; one run with two recording labels is listed as `not_checked` (it can be legitimate, e.g. two tasks) |
| Predictions misaligned with rows | Length and label checks against `w.y[test]` | Reordered rows raise when `y_true` is given; a real `Subset` round-trips |
| Floors leak test labels | Floors receive training labels only | Changing every test label leaves floor predictions identical |
| A high floor is read as misconduct | Fixed wording; never an error | Text snapshot test |
| Intervals too narrow because windows are correlated | Resample subjects, never windows | Duplicating every window leaves the interval unchanged |
| Confident output from 2–4 subjects | No interval or p below 6 | Real 3-subject `bcic2a` split returns per-subject scores only |
| **Band swap creates false reliance** | Remove edge jump, taper, collateral limit, 0.01 resolution | 1–40 Hz decoder control must show none; the plain-FFT version must *fail* the same test |
| Swapped windows are off-distribution, so the drop overstates reliance | Same-run real donors; whole-window scale; wording "loses accuracy without" | High-band-only decoder control; documented limit |
| Redundant components hide reliance (drop near 0, still usable) | Wording: "no drop detected", never "not used" | Text snapshot test |
| Reliance is meaningless for subject-level labels | Applicability test | ds004504 returns `not_checked` |
| "Clean" read as "valid" | Report lists what was not checked; v2 non-claims kept | A report with no findings still prints its `not_checked` list |
| Memory or runtime on an 8 GB machine | Batched swaps; accepts memory-mapped `X` | Peak memory and time recorded on ds004504-sized input |
| Upstream changes break adapters | About 30 lines each; read columns, not internals | Adapter tests against pinned and latest braindecode |
| Torch enters the core | No such import in `src/` | Import test in a clean environment with core dependencies only |
| v2 reproducibility breaks | Locked files untouched | `test_oracle_lock.py`, `test_engine_equivalence.py`, unchanged |

**Limits no test removes.** Provenance is what the user declares: a wrong subject column gives a wrong answer. v3 cannot
see leakage that happened before the windows existed, such as normalising a full recording or pretraining on the test
set. v2's P7 covers the declared part of the latter.

---

## 6. Build roadmap

Every milestone starts with failing tests and ends with the full existing suite, `ruff` and `mypy --strict` green, plus
the real-data gate shown. Stop at each gate for owner review.

| | Scope | Files | Real-data gate |
|---|---|---|---|
| **M1** | Lean install, `Windows`, `check_split`, findings | `__init__.py`, `windows.py`, `split.py`, `findings.py`, `pyproject.toml`; `tests/unit/test_{windows,split,lean_import}.py`, `tests/realdata/test_split_real.py`, `tests_torch/test_braindecode_adapter.py` | Overlap equals brute force on BNCI2014_001. The core imports with no MNE, MOABB or matplotlib. Every v2 test passes unchanged |
| **M2** | Floors, subject-level uncertainty, `compare` | `floor.py`, `evaluate.py` + tests | `group` floor = 1.0 on ds004504 naive folds. The 3-subject split refuses an interval |
| **M3** | Reliance | `reliance.py` + tests | All Stage 0 controls pass. **If they do not after an honest attempt, cut `reliance.py`** |
| **M4** | PyTorch, end to end | `examples/braindecode_audit.py`, `examples/openeegbench_audit.py` | A real braindecode network trained on local BNCI2014_001 goes through all four calls |
| **M5** | Proof and release | `docs/V3_PREREG.md` first, then `scripts/v3_proof.py`, `results/v3/`, README rewrite | Stage A runs as registered. All README numbers come from `results/v3/` |

- `tests_torch/` sits outside `tests/` and runs in a separate `.venv-torch`. `.venv` stays torch-free, as
  `test_fm_embeddings.py` requires. A `torch` 2.16.0 wheel exists for this Mac and Python 3.15 (pip dry run).
- **Not in v3.0:** regression targets, sequence labelling, streaming, duplicate-recording detection, across-subject
  swaps, an HTML report, a leaderboard.

---

## 7. Boundaries and owner decisions

**Untouched throughout:** `eval/LOCK.sha256`, `core/**`, `probes/**`, `container.py`, `pipelines.py`,
`results/census/*`, `results/demo/*`, `docs/V2_PREREG_PACKET.md`, `paper/`.

Decided by the owner on 2026-12-24:

| # | Decision | Outcome |
|---|---|---|
| 1 | Ticket `NC-V3-001` | Approved for M1–M5; stop at each gate |
| 2 | `[v2]` extra (breaking), version 3.0.0 | Approved. A v2 command without the extra must name the install command. The branch carries `3.0.0.dev0` until M5 |
| 3 | Network access beyond CLAUDE.md §9 | Approved: read-only GitHub, and read-only Hugging Face datasets, `.tsv`/`.json` only for Stage A (never `dataset.zarr/`) |
| 4 | Auditing public benchmark code and splits | Approved as factual software auditing. Papers are never characterised or scored (§6) |
| 5 | `permute_labels_within_run` on row indices | Approved in principle. The exact owner-review diff must be drafted before M3 starts |

CLAUDE.md and the allowlist are owner-edited; I will not change them.

### `[UNVERIFIED]`

1. Filtering of the hosted OpenEEGBench windows. Every sidecar sampled says `SoftwareFilters: "n/a"`. The owner reports a
   0.1 Hz high-pass (0.5 Hz for windows of 2 s or less) from the EUSIPCO 2026 paper; the hosted files do not confirm it.
2. GPU time and cost of Stage B. Not measured.
3. Tools still marked "not read" in `docs/PRIOR_ART.md`.

### Resolved on 2026-12-24

- **Hosted data.** On Hugging Face, `braindecode/` `physionet`, `faced`, `bcic2a`, `chbmit`, `isruc-sleep`, `bcic2020-3`,
  `arithmetic_zyma2019` and `mdd_mumtaz2016` are public and not gated. `seed-v`, `seed-vig`, `tuab` and `tuev` refuse
  anonymous access under those names, so Stage A leaves them out.
- **Metadata without EEG.** Each recording has `*_events.tsv`, `*_channels.tsv` and `*_eeg.json` beside `dataset.zarr/`, plus
  one `participants.tsv`. Stage A needs no large download.
- **Sampling rate.** 200 Hz in all 12 sidecars sampled from each of `physionet`, `bcic2a`, `faced`, `chbmit` and
  `isruc-sleep`. Bands must stay below 100 Hz.
- **Predictions.** `open_eeg_bench.benchmark()` returns a summary `pd.DataFrame`, not per-window predictions.
- **MOABB.** 1.7.2 is the latest on PyPI.
- **braindecode issues.** #1965 is our own RFC. #1947 tracks "NSP: Neural State Prediction: Obstructing Shortcut Learning in
  EEG Foundation Models"; #1946 tracks MSDE. NSP is a pretraining method, not an audit tool, so it does not overlap v3.
