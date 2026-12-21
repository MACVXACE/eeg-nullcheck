# RFC submission checklist (owner posts manually)

Status: neither RFC has been posted. Both files stay labelled "draft outline, not yet submitted upstream". Claude Code
does not open issues, discussions or PRs on external repositories; the owner reviews and posts each one by hand.

All facts in the two outlines were re-checked on 2026-12-21 by `scripts/audit_rfcs.py` (local evidence only: the
committed card fixtures verified against `tests/fixtures/hf_cards/SHA256SUMS`, the P7 source, and the installed
moabb 1.7.2). Re-run it before posting; it must end in `0 failed`:

```
.venv/bin/python scripts/audit_rfcs.py
```

## 1. braindecode: machine-readable training data on model cards

| Item | Value |
|---|---|
| Source file | `docs/rfc/braindecode_training_data.md` |
| Target repository | `braindecode/braindecode` on GitHub (URL as written in the committed card fixtures) |
| Tab | **Issues** (new issue, feature request). Whether the repository has Discussions enabled was not checked (no network); if it has, an RFC with open questions may fit there better. Check before posting. |
| Title | `RFC: machine-readable training-data block on braindecode Hugging Face model cards` |
| Body | Line 1 below, then the file from `## 1. Problem` to the end, verbatim. |
| Body line 1 | `Outline from NullCheck v2.0.0 (https://github.com/MACVXACE/eeg-nullcheck/tree/v2.0.0). Card facts are from snapshots committed at that tag.` |
| Drop from body | The `# RFC outline …` heading and the `**Status: …**` paragraph (internal to this repo). |

Checks passed (`scripts/audit_rfcs.py`):

- All 15 card fixtures match `SHA256SUMS` byte for byte.
- Every card quotation in §1 is present verbatim in its fixture: the signal-jepa subject split, the STEEGFormer
  BNCI2014_001 session note, the MIRepNet downstream note, the `private:` rows (LaBraM, STEEGFormer, NeuroRVQ only),
  the BIOT PREST/IIIC rows, the "Incomplete list" bullets (LaBraM, ZUNA only), "holds a subset" (EEGPT, STEEGFormer
  only), the cards with `datasets:` but no training-data section (EEGX, samba-2s), ZUNA as the only card without the
  preamble, the external `base_model` values, and the two cards with no weight files (Labram, REVE).
- The proposal's example `datasets:` list equals the signal-jepa card's `cardData.datasets`.
- The code-backing claims match the v2.0.0 source: 9 `raise CardFormatChanged` sites, NC-E014/NC-E015 codes, the
  README-vs-`cardData` check in `parse_card`, and the named functions and constants.
- Every NullCheck link is pinned to `v2.0.0` and its target exists at that tag; no relative links remain.

Before posting:

- [ ] Re-run `scripts/audit_rfcs.py`.
- [ ] Check whether braindecode has a Discussions tab and pick Issues or Discussions.
- [ ] Search existing braindecode issues for a duplicate.
- [ ] §3 "Accessor" leaves the accessor name to upstream because braindecode is not installed here. Optionally
      inspect braindecode's current card accessor and name it.

## 2. MOABB: split visibility and accession semantics

| Item | Value |
|---|---|
| Source file | `docs/rfc/moabb_evaluation_hook.md` |
| Target repository | `NeuroTechX/moabb` on GitHub (installed moabb 1.7.2 metadata: `Repository`, `Bug Tracker` = `https://github.com/NeuroTechX/moabb/issues`) |
| Tab | **Issues** (the tracker moabb's package metadata declares). Discussions availability not checked. |
| Title | `RFC: opt-in on_split callback for evaluations, and documented nemar_id semantics` |
| Body | Line 1 below, then the file from `## 1. Problem` to the end, verbatim. |
| Body line 1 | `Outline from NullCheck v2.0.0 (https://github.com/MACVXACE/eeg-nullcheck/tree/v2.0.0), checked against moabb 1.7.2.` |
| Drop from body | The `# RFC outline …` heading and the `**Status: …**` paragraph. |

Checks passed (`scripts/audit_rfcs.py`):

- Installed moabb is 1.7.2.
- All four evaluations wrap `cv_class` in their splitter. Within-session splits a per-session slice with
  `reset_index(drop=True)`; cross-session calls `self.cv.split(y, metadata)`.
- Result records carry counts (`n_samples`), never train/test indices. Within-session yields one fold-averaged
  record per session unless `cv_class` defines `get_metadata`. §1.1 was corrected to say this; the earlier draft said
  "scores per fold".
- 156 of the 161 public non-abstract `BaseDataset` subclasses in `moabb.datasets` set `nemar_id`; the five without
  are `FakeDataset`, `FakeVirtualRealityDataset`, `Lenaig2026`, `Schrag2026Pediatric`, `Wang2026`. No dataset class has
  an OpenNeuro accession attribute.
- `Lee2019_MI.nemar_id == "nm000338"`, and the Lee2019 module downloads from GigaDB via `Lee2019_URL`.
- The `aliases.yaml` rows quoted in §1.2 exist.
- Every NullCheck link is pinned to `v2.0.0` and its target exists at that tag.

Before posting (blocking):

- [ ] **§4 says the code backing is "to be written before any upstream contact" and is not yet written.** Write the
      patch sketch and the real-data adapter test on BNCI2014_001 first, or remove that sentence on purpose.
- [ ] Resolve §5's first open question (metadata columns for a one-to-one join) on D-B, as the outline says.
- [ ] Re-run `scripts/audit_rfcs.py`; search existing moabb issues for a duplicate.

## Both

- [ ] Post from the owner's own account; do not mention this checklist.
- [ ] After posting, record the issue URLs in `docs/RUNLOG.md`, and change each file's status line to "submitted
      upstream on <date>: <URL>".
