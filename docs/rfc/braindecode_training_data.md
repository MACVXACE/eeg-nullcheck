# RFC outline: machine-readable training data on braindecode model cards

Status: submitted upstream on 2026-12-22: https://github.com/braindecode/braindecode/issues/1965 draft outline, not yet submitted upstream.** Written for NullCheck v2.0.0 (NC-V2-001 Module D,
[`docs/V2_FM_PLAN.md`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/docs/V2_FM_PLAN.md) §6.2). Nothing has been sent upstream. Opening an issue or PR is
outward-facing, so the owner decides whether and when to send it. Every NullCheck link below is pinned to tag
`v2.0.0`.

Scope: the curated `braindecode/<repo>` Hugging Face model cards. Every card fact below is from the snapshots
committed in [`tests/fixtures/hf_cards/`](https://github.com/MACVXACE/eeg-nullcheck/tree/v2.0.0/tests/fixtures/hf_cards) (exact bytes,
[`SHA256SUMS`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/tests/fixtures/hf_cards/SHA256SUMS); [plan](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/docs/V2_FM_PLAN.md) §1.3 Table 1 gives the commit
SHAs).

## 1. Problem

The cards declare training data twice, in two shapes that are not equally machine-readable:

| Location | Form | Machine-readable? |
|---|---|---|
| frontmatter `datasets:` (= Hub `cardData.datasets`) | flat list of ids | yes, but carries no stage, subset or exclusion |
| `<!-- braindecode:training-data -->` + `## Training data` | 4-column markdown table + free-text bullets | only by parsing prose |

A consumer that needs more than the flat id list has to parse markdown. NullCheck's Probe P7
([`src/eeg_nullcheck/fm/contamination.py`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/src/eeg_nullcheck/fm/contamination.py)) does this, and the gaps it
has to handle are:

1. **Facts that exist only in prose.** Granularity below dataset level is in bullets, not fields:
   - `signal-jepa@d7ce10fd`: Lee2019 subjects 1–40 for training, 41–47 as SSL validation, 48–54 unused;
   - `STEEGFormer-base@150c4156`: BNCI2014_001 official training session only, with the official test session used
     as the validation split;
   - `mirepnet-pretrained@34af751b`: BNCI2014_001, BNCI2015_001, BNCI2014_004 and AlexMI "were NOT used".

   P7 cannot use these without a free-text parser, so it prints them verbatim and keeps dataset-level verdicts
   (plan §2.4, owner decision Q4).
2. **Four ways of marking undisclosed or partial data:**
   - a `private:<name>` table row, not listed in `datasets:` (LaBraM, STEEGFormer, NeuroRVQ);
   - a normal id whose description alone says "private" or "obtained on request" (BIOT `PREST`, `IIIC`);
   - a `**Incomplete list.**` bullet (LaBraM, ZUNA);
   - "NEMAR [nmXXXXXX] holds a subset of it" inside a description (EEGPT, STEEGFormer).

   P7 has to match all four with a term list (`NONRELEASE_TERMS`) and a regex (`subset_ids`).
3. **Cards with `datasets:` but no training-data section:** `EEGX@c5920117`, `samba-2s-pretrained@8bec15ce`.
4. **Structural drift is the only failure signal.** The parser depends on the exact marker, heading and table header.
   Any change raises `CardFormatChanged` (NC-E015, nine raise sites). That is correct for an auditor, but it means a
   cosmetic edit upstream stops every downstream consumer. ZUNA's card already omits the preamble paragraph that the
   other cards carry.
5. **Lineage across hubs.** `base_model` can point outside `braindecode/` (`ZUNA` → `Zyphra/ZUNA1.1`, `samba-2s` →
   `Dcode-AI/SAMBA-2s`). P7 records these as unresolved, because the parent card's training data is not in the same
   format.

## 2. Proposal

Add a structured block to the frontmatter, next to `datasets:` (key names to be agreed upstream):

```yaml
datasets: [nm000338, nm000323, nm000273]   # unchanged
training_data_complete: true               # false when the authors know the list is partial
training_data:
  - id: nm000338                           # same id space as datasets:
    stage: pretraining                     # pretraining | finetuning | validation | ...
    subjects: "1-40"                       # optional; omitted = all
    sessions: null                         # optional
    split_role: train                      # optional: train | validation | excluded
  - id: nm000338
    stage: pretraining
    subjects: "41-47"
    split_role: validation
  - id: private:<name>                     # undisclosed corpus, as in the current tables
    stage: pretraining
```

- The markdown section stays as the human-readable rendering. The block is the source of truth.
- `split_role: excluded` replaces exclusion prose such as the MIRepNet note.
- `training_data_complete: false` replaces the `**Incomplete list.**` bullet.
- Ids keep the cards' current definition: MOABB class names, OpenNeuro/NEMAR accessions, Hub ids otherwise.

## 3. Code backing

- **Reference consumer:** [`fm/contamination.py`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/src/eeg_nullcheck/fm/contamination.py) (`parse_card`,
  `load_offline`, `fetch_live`) and the 15 committed [fixtures](https://github.com/MACVXACE/eeg-nullcheck/tree/v2.0.0/tests/fixtures/hf_cards), tested by
  [`tests/unit/test_p7_cards.py`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/tests/unit/test_p7_cards.py). A structured block would replace `_training_section`,
  `NONRELEASE_TERMS` and the `subset_ids` regex with a schema check.
- **Accessor:** a Python accessor for the block, next to wherever braindecode exposes the card's `datasets` list
  today. The existing braindecode accessor was not inspected for this draft (braindecode is not installed in
  NullCheck's audit environment), so its name and placement are left to upstream.
- **Conformance test:** run over every hosted curated card. It fails when the block and `datasets:` disagree, and when
  a card has weights but no block. P7 already runs the analogous check between the README `datasets:` and the Hub
  `cardData.datasets` (`CardRevisionMismatch`, NC-E014, in
  [`parse_card`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/src/eeg_nullcheck/fm/contamination.py)).

## 4. Non-goals

- No verdicts upstream. Whether a declared dataset contaminates an evaluation is a downstream decision.
- No naming or scoring of papers.
- No change to the existing `datasets:` key or to Hub metadata semantics.
- No new requirement for cards that ship no weights (`Labram@01481736`, `REVE@8d9dc98c`).

## 5. Open questions for upstream

- Subject/session encoding: ranges as strings, explicit lists, or a reference to dataset-native ids?
- Should `stage` be a closed vocabulary?
- How should a `base_model` outside `braindecode/` declare its training data?
