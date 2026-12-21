# RFC outline: split visibility and accession semantics in MOABB

**Status: draft outline, not yet submitted upstream.** Written for NullCheck v2.0.0 (NC-V2-001 Module D,
[`docs/V2_FM_PLAN.md`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/docs/V2_FM_PLAN.md) §6.3). Nothing has been sent upstream. Opening an issue or PR is
outward-facing, so the owner decides whether and when to send it. Every NullCheck link below is pinned to tag
`v2.0.0`.

Version examined: moabb 1.7.2 (pinned in [`pyproject.toml`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/pyproject.toml)), inspected locally on 2026-12-21.
NullCheck loads raws with `dataset.get_data()` and never uses a MOABB paradigm, because the paradigm's default channel
pick drops EOG/EMG ([`CLAUDE.md`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/CLAUDE.md) §3).

## 1. Problem

### 1.1 An evaluation's folds are not visible to an external auditor

NullCheck P1 (split overlap) and P2 (re-split gap) audit a user's `(train, test, groups)` split. For a MOABB
evaluation, that split is built and consumed inside the evaluation:

- `WithinSessionEvaluation`, `CrossSessionEvaluation`, `CrossSubjectEvaluation` and `WithinSubjectEvaluation`
  accept `cv_class` / `cv_kwargs` (default `StratifiedKFold`, `LeaveOneGroupOut`, and so on). They wrap these in
  `WithinSessionSplitter`, `CrossSessionSplitter`, `CrossSubjectSplitter` and `WithinSubjectSplitter`.
- The splitter is called as `self.cv.split(y, metadata)`. In the within-session path, `y` and `metadata` are
  per-session slices with a reset index (`metadata[ix].reset_index(drop=True)`), so the yielded indices are local to
  that slice.
- The result records never hold the indices, only counts (`n_samples`, `n_samples_test`). `CrossSessionEvaluation`
  yields one record per fold. `WithinSessionEvaluation` by default yields one record per session, with the fold
  scores averaged; it yields per-fold records only when `cv_class` defines `get_metadata`.

A recording `cv_class` can capture indices today. Mapping them back to dataset rows, though, depends on slicing order
inside the evaluation, which is not a documented contract.

### 1.2 `nemar_id` exists, but its meaning is undocumented

- In 1.7.2, 156 of the 161 public, non-abstract `BaseDataset` subclasses exported by `moabb.datasets` set a
  `nemar_id` class attribute. The five without one are
  `FakeDataset`, `FakeVirtualRealityDataset`, `Lenaig2026`, `Schrag2026Pediatric` and `Wang2026`.
- No class has an OpenNeuro accession attribute.
- `nemar_id` does not say whether it names the source of the bytes `get_data()` loads or a mirror. NullCheck NC-34
  ([SPEC](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/SPEC.md) §6 and appendix): `Lee2019_MI.nemar_id == "nm000338"`, but moabb 1.7.2 downloads Lee2019_MI from GigaDB via
  `Lee2019_URL`. For this dataset `nm000338` is metadata only.
- P7 therefore keeps hand-maintained alias rows
  ([`src/eeg_nullcheck/fm/aliases.yaml`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/src/eeg_nullcheck/fm/aliases.yaml): `BNCI2014_001` ↔ `nm000139`,
  `Lee2019_MI` ↔ `nm000338`), each with cited evidence. P7 matches these against model-card ids.

## 2. Proposal A: opt-in split callback

```python
evaluation = CrossSessionEvaluation(paradigm=..., datasets=[...], on_split=callback)

def callback(dataset, subject, session, train_idx, test_idx, metadata):
    """train_idx / test_idx index rows of `metadata`, the exact frame the splitter received."""
```

- Called once per fold, before fitting, with the frame that the indices refer to.
- Default `None`: no behaviour change and no cost.
- With it, NullCheck P1/P2 can audit a MOABB evaluation's own folds, not a reconstruction of them.

## 3. Proposal B: documented accession semantics

- Document `nemar_id` as one of two meanings: (a) the source `get_data()` downloads from, or (b) a mirror or
  catalogue entry only. Consider a separate field for the download source.
- Add an optional OpenNeuro accession (`ds…`) where one exists.
- Consumers could then derive dataset-id aliases from MOABB, instead of keeping rows like P7's by hand.

## 4. Code backing (to be written before any upstream contact)

- A minimal patch sketch against moabb 1.7.2: the `on_split` hook in the evaluation fold loops, plus a docstring for
  `nemar_id`.
- A NullCheck adapter test on BNCI2014_001 (D-B): run `CrossSessionEvaluation` with the callback. Check that the
  captured folds equal `LeaveOneGroupOut` over sessions recomputed from the same metadata, then pass them to P1 as the
  user split. MOABB holds out each session in turn. NullCheck's honest cross-session split holds out only the
  chronologically last one ([`CLAUDE.md`](https://github.com/MACVXACE/eeg-nullcheck/blob/v2.0.0/CLAUDE.md) §4), so P1/P2 report that difference rather than the test
  asserting it away. The test runs on real data under [`tests/realdata/`](https://github.com/MACVXACE/eeg-nullcheck/tree/v2.0.0/tests/realdata), which fails hard
  without it.
- Not yet written. No new dependency.

## 5. Open questions

- Paradigm epochs and NullCheck container rows are built differently (paradigm channel pick vs `get_data()` with
  cue = event + `interval[0]`). Which metadata columns (subject, session, run, onset) are needed to join them
  one-to-one? To be checked on D-B before the adapter test is written.
- Should the callback also receive the fitted pipeline? Proposed: no; indices only.

## 6. Non-goals

- No verdicts or NullCheck logic upstream.
- No change to default splitters or scoring.
- No naming or scoring of papers.
