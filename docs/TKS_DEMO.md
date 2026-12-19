# TKS demo: NullCheck in 60 seconds (scripted)

Everything on screen comes from the committed Day-8 demo outputs. The live commands re-render or read an existing
`nullcheck-report.json`. They compute nothing, need no EEG data and no network, and take about 5 s.

Commands and outputs below were verified on 2026-12-19 on the owner's Mac (`.venv`, macOS, Python 3.15.2) against the
committed `results/demo/` files (SHA-256 in `results/demo/SHA256SUMS` and `results/provenance.json`). The re-render
was verified with a different `--out` directory, and the printed paths differ only in that prefix.

## Pre-flight (before going on stage, not timed)

```sh
cd eeg-nullcheck
pip install -e .                       # once
shasum -a 256 -c results/demo/SHA256SUMS   # expect 10 x OK
rm -rf /tmp/nc-demo
```

Have one terminal (large font) and a browser ready. Keep `reports/demo/bnci2014_001/ts-lr/nullcheck-report.html` open in
a second browser tab as a fallback.

## Script

| Time | Say | Do / show |
|---|---|---|
| 0:00–0:08 | "EEG decoders can score well for the wrong reasons: shared subjects, subject fingerprints, trial order, eye and muscle signals. NullCheck runs six probes against your own pipeline and says, probe by probe, whether a shortcut could explain the score." | Terminal. |
| 0:08–0:18 | "Here is a resting-state dementia dataset, Alzheimer's versus control, audited with our default pipeline under the common shuffled 5-fold split." | Run command 1, then command 2. |
| 0:18–0:32 | "The common split says 0.901. Hold out whole subjects, the way the claim needs, and it drops to 0.727. That's a 17.4-point gap, RED." | Browser: point at the verdict strip: **headline 0.901**, **honest 0.727**, **gap 17.4 pp**, **RED**. |
| 0:32–0:45 | "Why? Recognize who the subject is, answer with that subject's training label, and you get 0.995, above the decoder itself. RED doesn't prove the decoder did this. It shows the shortcut is there under this split." | Scroll to **P3 · Identity-Lookup shortcut**: **lookup 0.995**, "subject-ID accuracy 0.990 (chance 0.015)", then the **Identity panel (P3)** bars. |
| 0:45–0:55 | "Compare a motor-imagery dataset. No gap, no trial-order or pre-cue signal. EOG alone is a little above chance: AMBER, not RED." | Run command 3. Point at P2 GREEN, P4 GREEN, P5 GREEN, P6 AMBER. |
| 0:55–1:00 | "GREEN never means valid. It means these six probes found nothing. Thresholds were locked before we saw any result." | Stop. |

## Commands (exact)

**1. Re-render the D-A report from its committed JSON (computes nothing, ~5 s):**

```sh
eeg-nullcheck report results/demo/ds004504/ts-lr/nullcheck-report.json --out /tmp/nc-demo
```

Expected output (14 paths):

```
/tmp/nc-demo/nullcheck-report.html
/tmp/nc-demo/figures/p1_shared_units.svg
/tmp/nc-demo/figures/p1_shared_units.png
/tmp/nc-demo/figures/p2_headline_vs_honest.svg
/tmp/nc-demo/figures/p2_headline_vs_honest.png
/tmp/nc-demo/figures/p3_identity_lookup.svg
/tmp/nc-demo/figures/p3_identity_lookup.png
/tmp/nc-demo/figures/p3_lookup_null.svg
/tmp/nc-demo/figures/p3_lookup_null.png
/tmp/nc-demo/figures/p3_subject_confusion.svg
/tmp/nc-demo/figures/p3_subject_confusion.png
/tmp/nc-demo/figures/p6_eeg_high_null.svg
/tmp/nc-demo/figures/p6_eeg_high_null.png
/tmp/nc-demo/provenance.json
```

**2. Open it:**

```sh
open /tmp/nc-demo/nullcheck-report.html
```

On screen (verdict strip): "headline (your split) 0.901 · 95% CI [0.880, 0.919] · chance 0.500"; "honest (cross-subject
(5 folds)) 0.727 · 95% CI [0.660, 0.789]"; "gap 17.4 pp · 95% CI [12.4 pp, 22.7 pp]"; summary "RED".
P3 card: "lookup 0.995", "identity lookup 0.995 rivals headline 0.901 (p=0.0010)", "subject-ID accuracy 0.990 (chance
0.015)".

**3. The contrast case, D-B (BNCI2014_001, 9 subjects, ts-lr):**

```sh
jq -r '.summary_state, (.probes | to_entries[] | "\(.key)  \(.value.verdict.state)  \(.value.verdict.reason)")' results/demo/bnci2014_001/ts-lr/nullcheck-report.json
```

Expected output:

```
RED
P1  RED  18 session(s) appear in both train and test
P2  GREEN  gap -0.3 pp (CI low -1.7 pp)
P3  N/A  labels vary within subject
P4  GREEN  trial position: 0.528 (p=0.0649)
P5  GREEN  pre-cue EEG 0.486 (p=0.7114)
P6  AMBER  eog alone beats chance: 0.528 (p=0.0050)
```

If asked "why is D-B RED?": the summary is the worst probe. P1 is RED only because the shuffled split mixes the two
sessions while the claim is cross-session. It's a statement about the split, not a shortcut. P2 shows the score does not
drop when the split is made honest (`docs/LIMITATIONS.md`, L2).

## Backup (if the browser fails)

Same command as 3 on the D-A JSON:

```sh
jq -r '.summary_state, (.probes | to_entries[] | "\(.key)  \(.value.verdict.state)  \(.value.verdict.reason)")' results/demo/ds004504/ts-lr/nullcheck-report.json
```

```
RED
P1  RED  65 subject(s) appear in both train and test
P2  RED  gap 17.4 pp (CI low 12.4 pp > 0)
P3  RED  identity lookup 0.995 rivals headline 0.901 (p=0.0010)
P4  SKIPPED  subject-level static label
P5  SKIPPED  no pre-cue windows (no cue onsets)
P6  GREEN  eeg_high alone 0.692 (p=0.2537)
```

## Do not say

- That any band or channel "is muscle" or "is eye movement" (SPEC §1 non-claims).
- Anything about any published paper, or that NullCheck is the first leakage detector (`docs/PRIOR_ART.md`).
- That GREEN means a result is valid, or that RED means misconduct.
