# Prior art and positioning (updated Dec 24 2026 for v3)

## What already exists, and what NullCheck must not claim

| Work | What it covers | Read? | Overlap with NullCheck |
|---|---|---|---|
| `wshuv-o/leakproof` (MIT, not on PyPI, 5 commits) | Generic leakage audit: group (subject/session) overlap, group-constant labels, temporal overlap and adjacency (`PurgedKFold`), duplicates, preprocessing fitted on full data, a single-column label probe. `estimate_inflation` re-runs a model under leaky vs safe CV and gives a CI. numpy/scipy/sklearn only; BNCI2014-001 demo; text/JSON output; CLI exit codes | README read Day 2 | **P1 and P2 overlap directly.** Its temporal-adjacency check overlaps our honest within-session split. Cite it; never call P1/P2 new |
| `2241314647/eeg-ml-leakage-checker` (3 commits) | CSV preflight: ID overlap across splits, exact/near duplicates, suspicious feature names, label-correlated features. Markdown report. Trains no models | README read Day 2 | Partial P1 overlap |
| `ssoufiene/shortcut_eeg` | Study notebooks on ds004504 v1.0.8: subject identity as a shortcut; JTT/GroupDRO/DFR mitigation fails subject-independently | README read Day 2 | **Same dataset and same phenomenon as our D-A demo.** Not a tool |
| Wang et al., arXiv 2410.03057 | Single-class-per-subject tasks (brain disease detection) degrade cross-subject mainly from shortcut learning on subject-specific features. Uses subject-discrimination and random-label tests (per the shortcut_eeg README) | Abstract only | **P3's idea is published.** NullCheck's Identity-Lookup is an operationalization of it. Cite |
| Brookshire et al. 2024 (Front. Neurosci.); Del Pup et al. 2025; Li et al. 2021 (block design); "Preventing data leakage in neural decoding" (bioRxiv 2026); julearn | Leakage and temporal confounds documented; general leakage-free pipelines | Previously cited | Motivation, not tools that audit an existing result |
| `R-Koda/splittrace` 0.1.0 (MIT, on PyPI, 5 commits, `9fc677d`) | Audits existing train/val/test assignments from metadata: subject mixing, half-open interval overlap in original-recording coordinates, chronological order, and shared ancestry through declared parent ids, with the evidence path. Missing metadata is UNKNOWN, not a pass. No model, no predictions. Quadratic; "small manifests only" | README read Dec 24 | **Overlaps v3 `check_split`** (subject and interval checks, val/test, unknown is not a pass). It traces derived examples; we do not |
| `ptapal/leakfence` 0.5.0 (MIT, on PyPI, 8 commits, `38111a9`) | `audit_split(train_idx, test_idx, subject, session, sample_range, recording, paradigm)` with `raise_if_failed()`: group overlap by claim, exact O(n log n + k) interval overlap per recording, shared rows. Also duplicate rows, a fit guard, leak-free window splits, independent-window counts | README and overlap source read Dec 24 | **Closest to v3 `check_split`: nearly the same inputs and results.** It has no val argument and no framework adapters. It checks no predictions or trained model |
| `YG-paaleee/eegauge` (MIT, 16 commits, `19ed226`) | Dataset cards for public EEG sets. Runs its own CSP+LDA baseline on four MOABB motor-imagery sets with the split named, chance level, binomial test and per-class metrics. Metadata cards for EEGDash sets | README read Dec 24 | Shares the aim (state the split, show an honest baseline). It scores its own baseline, not a user's finished evaluation. Its binomial test counts trials, not subjects |
| PhysioTRACE, arXiv 2609.34466 (v2, Dec 21 2026); `physiotrace` (MIT, on PyPI) | Does a linear head on a model's embeddings *rely on* acquisition provenance (reference, site, device)? Compares an exposed head with a control head when the association is reversed, removes the provenance subspace, checks against matched random controls. Subject-clustered bootstrap; rejects a cluster on both sides. EEG and ECG. The library takes embeddings and fits its own heads. The paper adds a nonlinear head (K.8) and an end-to-end fine-tuned CBraMod (K.11) as secondary analyses | README, abstract, K.8 and K.11 read Dec 24; rest of the paper skimmed | **"Reliance, not decodability" is published, and not only for frozen encoders.** v3 M3 differs in what it tests: input bands and channels of the user's own trained model, through `predict` alone. No input band or channel swap was found in the paper |
| `JOYJIT-06/LeakCheck`, `coopylee1/ocular-confound-auditor`, `kartic03/eeg-fm-shortcut-audit`, `ImSpxrsh/stew-shortcut-audit`, `neural-processing-lab/SimpleB2T`, `roy056/iccit26-eeg-stimulus-structure-audit` | A benchmarking framework, an ocular-confound auditor (close to P6 eog), an acquisition-shortcut audit, timing shortcuts in brain-to-text, a stimulus-structure audit | Not read (names/descriptions only) | Possible overlaps with P4, P5 and P6. Owner reads before outreach |

## Honest positioning

NullCheck does not introduce leakage detection, the subject-identity shortcut, or the
segment-vs-subject gap on ds004504. Its contribution is narrower:

1. **One EEG-native battery** that runs P1–P6 against *your* pipeline on *your* MNE / MOABB / BIDS
   data. It includes probes that the generic tools above lack:
   - P3 Identity-Lookup under your split;
   - P4 within-run sequence structure;
   - P5 pre-stimulus EEG with epoch-local processing and a sample-index guard;
   - P6 EOG/EMG/high-band sensitivity.
2. **Pre-registered, hash-locked verdict rules** with permutation nulls that match the label
   structure (subject-level vs within-run).
3. **A single-file HTML report** with explicit non-claims.

The README and outreach must state "builds on leakproof / Wang et al. / Brookshire et al.", not
"first tool to".

## v3 positioning (NC-V3-001)

**Not new, and never to be claimed as new:** checking an existing split for shared subjects or overlapping windows
(`leakproof`, `leakfence`, `splittrace`); reporting unknown instead of clean; testing reliance instead of decodability
(PhysioTRACE); resampling subjects instead of windows; exact sign-flip tests; baselines that ignore the input
(scikit-learn's `DummyClassifier`).

**`check_reliance` is a form of permutation importance.** scikit-learn's `permutation_importance` permutes one feature column and
reports the drop in the metric (docstring read Dec 24, version 1.10.0). v3 permutes a frequency band or a channel group between
windows of one recording. Studies that perturb the spectrum of a trained EEG network's input exist as well; they have not been read for
this project `[UNVERIFIED]`, so no statement about being first may be made.

**What v3 may claim, once each part is built and passes its gate:**
1. M1: the same split facts read directly from braindecode and MNE objects, with val/test leakage included. This is
   convenience, not novelty.
2. M2: no-EEG baselines scored on the user's own finished split, and a refusal to give intervals when there are too few test
   subjects. None of `leakfence`, `splittrace` and EEGauge does both on supplied predictions; `leakproof` is known from its README only.
3. M3: permutation importance for bands and channel groups of an arbitrary trained model, with controls that catch the method's own
   artefacts (window edges, dropout, single-label recordings).

**Checked again on Dec 24 before the README was written** (local copies): `leakfence` 0.5.0 source (its permutation tests are about how
the split was built, not about predictions), `splittrace` 0.1.0 source (states that its pair scan is quadratic), EEGauge README,
PhysioTRACE v2 full text (no match for "frequency band", "channel swap", "channel permut" or "input-level"), and the evaluation code
of `open-eeg-bench` 0.6.0 and `moabb` 1.7.2 (both return scores, not predictions).

Tools marked "Not read" above must be read before any "no other tool" statement leaves this repository.
