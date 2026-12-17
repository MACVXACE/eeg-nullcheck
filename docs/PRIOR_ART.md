# Prior art and positioning (updated Day 2, Dec 17 2026)

## What already exists, and what NullCheck must not claim

| Work | What it covers | Read? | Overlap with NullCheck |
|---|---|---|---|
| `wshuv-o/leakproof` (MIT, not on PyPI, 5 commits) | Generic leakage audit: group (subject/session) overlap, group-constant labels, temporal overlap and adjacency (`PurgedKFold`), duplicates, preprocessing fitted on full data, a single-column label probe. `estimate_inflation` re-runs a model under leaky vs safe CV and gives a CI. numpy/scipy/sklearn only; BNCI2014-001 demo; text/JSON output; CLI exit codes | README read Day 2 | **P1 and P2 overlap directly.** Its temporal-adjacency check overlaps our honest within-session split. Cite it; never call P1/P2 new |
| `2241314647/eeg-ml-leakage-checker` (3 commits) | CSV preflight: ID overlap across splits, exact/near duplicates, suspicious feature names, label-correlated features. Markdown report. Trains no models | README read Day 2 | Partial P1 overlap |
| `ssoufiene/shortcut_eeg` | Study notebooks on ds004504 v1.0.8: subject identity as a shortcut; JTT/GroupDRO/DFR mitigation fails subject-independently | README read Day 2 | **Same dataset and same phenomenon as our D-A demo.** Not a tool |
| Wang et al., arXiv 2410.03057 | Single-class-per-subject tasks (brain disease detection) degrade cross-subject mainly from shortcut learning on subject-specific features. Uses subject-discrimination and random-label tests (per the shortcut_eeg README) | Abstract only | **P3's idea is published.** NullCheck's Identity-Lookup is an operationalization of it. Cite |
| Brookshire et al. 2024 (Front. Neurosci.); Del Pup et al. 2025; Li et al. 2021 (block design); "Preventing data leakage in neural decoding" (bioRxiv 2026); julearn | Leakage and temporal confounds documented; general leakage-free pipelines | Previously cited | Motivation, not tools that audit an existing result |
| `R-Koda/splittrace` ("metadata-first audits for EEG") | Unknown | **Not read** (GitHub fetch limit hit twice) | Owner must read before outreach |
| `YG-paaleee/eegauge`, `JOYJIT-06/LeakCheck`, `coopylee1/ocular-confound-auditor`, `kartic03/eeg-fm-shortcut-audit`, `ImSpxrsh/stew-shortcut-audit`, `neural-processing-lab/SimpleB2T`, `roy056/iccit26-eeg-stimulus-structure-audit` | Leakage-aware dataset cards, a benchmarking framework, an ocular-confound auditor (close to P6 eog), an acquisition-shortcut audit, timing shortcuts in brain-to-text, a stimulus-structure audit | Not read (names/descriptions only) | Possible overlaps with P4, P5 and P6. Owner reads before outreach |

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
