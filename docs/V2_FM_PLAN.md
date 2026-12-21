# V2_FM_PLAN.md — NullCheck-FM design (ticket `NC-V2-001`, Stop Gate 2)

**Branch:** `v2-fm-shortcut-tax` (from `v1.0.0`). **Status:** design only, awaiting owner approval. No `src/`,
`scripts/`, test or config file was written for this plan.

**Guardrails this design keeps:**
- Zero edits to the 20 files in `eval/LOCK.sha256` (`core/**`, `probes/**`, `container.py`, `pipelines.py`). Every v2
  module *imports* locked code. None of them patches, subclasses-in-place or monkeypatches a locked module.
- No synthetic EEG. Fixtures are copies of real fetched cards and real dataset files. `tests/test_no_synthetic.py`
  and `tests/synthetic_allowlist.txt` are untouched. No v2 module needs a new RNG draw.
- `.venv/` stays torch-free: `torch` and `braindecode` live only in a separate extractor environment. A test asserts
  that neither package is importable in `.venv` and that nothing under `src/` imports either.
- Network use: only the NC-V2-001 allowlist (CLAUDE.md §9). See §1.1 and open decision Q1 (downloading weights is
  *not* on the allowlist).

---

## 1. Live model-card verification (done 2026-12-19)

### 1.1 Method

- **Endpoints**, read-only HTTPS GET only:
  - `https://huggingface.co/api/models?author=braindecode&limit=200` (Hub metadata listing);
  - `https://huggingface.co/api/models/braindecode/<repo>` (per-repo metadata: `sha`, `cardData`, `siblings`, `private`,
    `gated`);
  - `https://huggingface.co/braindecode/<repo>/raw/main/README.md`.
- **Fetch time:** `2026-12-19T08:00:59Z`. The `signal-jepa*` repos were fetched a few minutes later.
- **Stability check:** the commit SHA of every card in Table 1 was read again after the README fetch, and all 10 were
  unchanged (`SAME`).
- **Storage:** snapshots are in the session scratchpad, not committed (see Q2).
- **Size:** the listing returned 148 repos under `braindecode/`.

### 1.2 Card format (identical across all curated cards)

1. **YAML frontmatter.** Observed keys: `library_name`, `license`, `tags`, `datasets`, plus `base_model`,
   `pipeline_tag` and `model-index` on some cards.
   - `datasets:` is a flat list of ids.
   - The API `cardData.datasets` equals the frontmatter list for every card fetched.
2. **Training-data section.** It sits under the HTML marker `<!-- braindecode:training-data -->`, followed by
   `## Training data`.
   - It contains a 4-column table: `` | `datasets:` id | Dataset | Stage | Modality | ``.
   - Bullet notes follow the table.
   - The card's own definition reads: "ids are … MOABB class names for MOABB datasets, OpenNeuro / NEMAR accessions,
     Hub ids otherwise. `nm`/`on` ids are datasets on NEMAR (`on` = NEMAR's copy of the OpenNeuro dataset with the same
     number). Rows marked `private:` are data the authors did not release; they are not in `datasets:`."
   - ZUNA's section omits that preamble paragraph, so the parser must not depend on it.
3. **Disclosure signals seen in the wild:**
   - `private:<name>` table rows (LaBraM, STEEGFormer, NeuroRVQ);
   - a `**Incomplete list.**` bullet (LaBraM ×2, ZUNA);
   - "NEMAR [nmXXXXXX] holds a subset of it" inside a description (EEGPT, STEEGFormer);
   - a private corpus listed under a normal id with "private" only in its description (BIOT `PREST`);
   - umbrella-corpus notes ("`TUEG` … contains … TUAB, TUEV, TUSZ, TUAR, TUSL and TUEP");
   - subject- and session-level notes in free text (Signal-JEPA "subjects 1-40"; STEEGFormer "BNCI2014_001 (official
     training session only)");
   - explicit exclusions (MIRepNet: "BNCI2014_001 … were NOT used for these weights").
4. **The repo-level `private: False` API flag means repo visibility.** It is unrelated to `private:` corpus rows, and the
   parser keeps the two separate.

### 1.3 Table 1: verified foundation-model cards

| Repo (`braindecode/…`) | Commit SHA | README SHA-256 | Frontmatter keys | `datasets:` | `private:` rows / disclosure notes | `base_model` | Weights |
|---|---|---|---|---|---|---|---|
| `labram-pretrained` | `c644177b77f70f46705897482d5e47f91bdcdc3a` | `cd252e78f3a259d7e5fa7776fe552af893e4e1fb93d1b603a8c743bf9ff9ca64` | library_name, license, tags, datasets | BCIC-IV-1, Emobrain, WAY-EEG-GAL, Inria-BCI-Challenge, on004362, Trujillo2020, Trujillo2017, SEED, SEED-IV, SEED-GER, SEED-FRA, nm000385, SPIS-Resting-State, nm000216, TUAR, TUEP, TUSZ, TUSL | `private:LaBraM-self-collected-EEG` (342.23 h); **Incomplete list** ("released checkpoint's exact cohort is not confirmed") | — | model.safetensors, pytorch_model.bin |
| `eegpt-pretrained` | `219dd7b2d1e294007ea88b0a4dfec73b90bd2b6e` | `61787086c4ed84ff58c9404a098b170367e79e8bc5d0a1ae86982c20a3b0b348` | library_name, license, tags, datasets | on004362, nm000172, nm000126, SEED, nm000166 | none. Table ids `Wang2016`, `M3CV`, with "NEMAR nm000126 / nm000166 holds a subset". `BCIC-IV-2a` appears 3× **outside** the training-data section (downstream scripts) | — | model.safetensors, pytorch_model.bin |
| `signal-jepa` | `d7ce10fd888f1ea167bc587d8a9cc702c7ad9adb` | `3953406b63ec5eb2a9fe5ef8ff13860d59410a40181fd1a0adeb4cecf015e0b9` | license, library_name, tags, datasets | nm000338, nm000323, nm000273 | none. Note: "on Lee2019 subjects 1-40, all three paradigms pooled … 41-47 = SSL validation … 48-54 not used" | — | model.safetensors, pytorch_model.bin |
| `STEEGFormer-base` | `150c4156e07b31b095ac8c921cc7a744c94aead3` | `55dcbd852bdd8d1076cf78df1af8a274f23e23a9d8facdc8383c0280cefe8c26` | library_name, tags, license, datasets | nm000245, nm000172, nm000139, nm000135, nm000137, Won2022, nm000129, nm000339, nm000238, SEED-V | `private:KU-Leuven-in-house-EEG`. Note: "BCI-Comp-IV2a → BNCI2014_001 (official training session only; the official test session was the validation split)" | — | model.safetensors, pytorch_model.bin |
| `mirepnet-pretrained` | `34af751b8acb937f30771c38d44c853bb011db79` | `475fed72276ae40560a6684fe97a7a3a162e91e6c7032d3ffe841da337bc94da` | library_name, license, tags, datasets | nm000171, on004362, nm000250, nm000146, nm000115, nm000338, nm000245 | none. Note: "Downstream datasets (BNCI2014_001, BNCI2015_001, BNCI2014_004, AlexMI) were NOT used for these weights"; hybrid SSL + **supervised MI** pretraining | — | model.safetensors, pytorch_model.bin |
| `cbramod-pretrained` | `f97752d786867c45e8da6a18c22d2ed542592b6e` | `03451ee0f5d699db0eec6ea5b562de545c4d0245713533edbbcdd35b8d6f90f3` | license, datasets, library_name | TUEG | none. Umbrella note (TUEG ⊃ TUAB/TUEV/…; "TUAB/TUEV not removed") | — | model.safetensors, pytorch_model.bin |
| `braindecode-bendr` | `c8065b74b372be3f3a941872010dc5178c951f51` | `7c5619bc6c910b9a69d368329db246127ba7d0ccca0eb1bc874227905fd9b78a` | library_name, license, tags, datasets | TUEG | none. Umbrella note | — | model.safetensors |
| `ZUNA` | `5643b36d7c61b8b4284fe5332b405653242ac631` | `23330cf360c4f26c7fa46c766596d551d91f810231ef8d2b528859a70beba73e` | license, library_name, tags, pipeline_tag, datasets, base_model | TUEG | **Incomplete list**: "corpus also includes OpenNeuro datasets that the papers … do not list" (208 datasets, TUH + OpenNeuro) | `Zyphra/ZUNA1.1` (outside `braindecode/`) | model.safetensors |
| `biot-pretrained-six-datasets-18chs` | `ea9660f7ff925c551c56142a0f469ed75eef861d` | `951f222faeba2b385a6574834a7830401c4a048f9e965ccd3377f590c12df5da` | library_name, license, tags, datasets, base_model | SHHS, PREST, nm000110, IIIC, TUAB, TUEV | no `private:` row, but `PREST` is described as a "private resting-EEG corpus" and `IIIC` as "obtained on request"; supervised training on TUAB/TUEV/CHB-MIT/IIIC train sets | `braindecode/biot-pretrained-shhs-prest-18chs` (`499cd87f…`) | model.safetensors, pytorch_model.bin |
| `neurorvq-eeg-pretrained` | `56ce74ce061428ec7829a648c29a462e8ca254ff` | `8dce1cc503e976732f48632ab6c79c7aa087259d7db4e66ce069f9ad5b8208b8` | license, library_name, tags, datasets | BCIC-IV-1, WAY-EEG-GAL, on004362, nm000216, Inria-BCI-Challenge, Trujillo2020, Trujillo2017, SPIS-Resting-State, TUAR, nm000385, TUEP, TUSZ | `private:NeuroRVQ-self-collected-motor-EEG` ("Proprietary ~235 h") | — | model.safetensors, pytorch_model.bin |

**Also fetched (parser edge cases):**

| Repo | Commit SHA | What it shows |
|---|---|---|
| `SignalJEPA-pretrained` | `3241dff6…` | Deprecated (tag `deprecated`); points to `signal-jepa` |
| `signal-jepa_without-chans` | `45c52eae…` | Same data as `signal-jepa` |
| `Labram-Braindecode` | `86880ee0…` | Same list as `labram-pretrained`; weights `braindecode_labram_base.pt` |
| `biot-pretrained-prest-16chs` | `1f9c6b83…` | Single-row card |
| `biot-pretrained-shhs-prest-18chs` | `499cd87f…` | Parent of the six-dataset BIOT |
| `codebrain-pretrained` | `61d42ea5…` | TUEG; same pattern as CBraMod |
| `eegdino-small-pretrained` | `14fec6c3…` | TUEG; same pattern as CBraMod |
| `STEEGFormer-*` | — | Other sizes not fetched |
| `EEGX` | `c5920117…` | `datasets: [tuab]` but **no training-data section** |
| `samba-2s-pretrained` | `8bec15ce…` | `datasets:` present, **no training-data section**; external `base_model: Dcode-AI/SAMBA-2s` |
| `Labram` | `01481736…` | Architecture-only card ("No pretrained weights"); **no weight files** in `siblings` |
| `REVE` | `8d9dc98c…` | Architecture-only card ("No pretrained weights"); **no weight files** in `siblings` |

### 1.4 What the cards say about our three verified datasets

- **D-C `Lee2019_MI` (nm000338) is in the pretraining data of `signal-jepa` and `mirepnet-pretrained`.**
  - Signal-JEPA used subjects 1–40, which covers all of D-C's pre-registered subjects 1–10.
  - Signal-JEPA also lists the same OpenBMI cohort's ERP (nm000323) and SSVEP (nm000273) paradigms.
  - MIRepNet's pretraining includes **supervised** MI labels.
- **D-B `BNCI2014_001` (nm000139) is in the pretraining data of `STEEGFormer-base`.**
  - Only the official training session was used for training. The test session was its **validation split**, so it
    influenced checkpoint selection.
  - MIRepNet explicitly excludes BNCI2014_001.
- **D-A `ds004504` / `on004504` appears in no fetched card.** ZUNA's incomplete-list note covers unlisted OpenNeuro
  datasets, and ds004504 is an OpenNeuro dataset.

These are statements of card text, not P7 output. P7 will reproduce them from the committed fixtures (§2.7) before any
census number exists.

---

## 2. Module A: Probe P7 pretraining-contamination auditor (`src/eeg_nullcheck/fm/contamination.py`)

### 2.1 Fetch protocol (live mode)

- **URL allowlist, enforced in code.**
  - Regexes: `^https://huggingface\.co/braindecode/[A-Za-z0-9._-]+/raw/main/README\.md$` and
    `^https://huggingface\.co/api/models/braindecode/[A-Za-z0-9._-]+$`.
  - Any other URL raises `CardNotAllowlisted` (NC-E013) before any socket opens.
  - Transport: stdlib `urllib.request`, GET only, timeout 30 s, no retries, no new dependency.
- **SHA sandwich.**
  1. GET the API → `sha_before`, `cardData`, `siblings`.
  2. GET the raw README.
  3. GET the API → `sha_after`.
  4. If `sha_before != sha_after`, raise `CardRevisionMismatch` (NC-E014).
  - Pinning to a commit by URL (`/raw/<sha>/README.md`) is not on the §9 allowlist. The sandwich is how a README is
    bound to a commit SHA without it (Q1).
- **Cross-checks:**
  - Frontmatter `datasets:` must equal API `cardData.datasets` (order-insensitive). Otherwise raise
    `CardRevisionMismatch`.
  - `base_model` is followed recursively **only inside `braindecode/`**, with a depth limit of 3. An external
    `base_model` is recorded as unresolved.
- **Offline mode** (default for tests and the census `--offline` path): reads a fixture directory. It runs under the
  existing `builders._common.offline()` socket guard.

### 2.2 Parser output schema (`CardFacts`, frozen dataclass, JSON-serialisable)

| Field | Type | Source |
|---|---|---|
| `repo` | str | input |
| `commit_sha` | str (40 hex) | API `sha` |
| `readme_sha256` | str | SHA-256 of the README bytes |
| `fetched_utc` | str | clock; stripped in determinism tests |
| `frontmatter_keys` | tuple[str] | `yaml.safe_load` of the text between the first two `---` lines (pyyaml 6.0.5 is already pinned) |
| `datasets` | tuple[str] | frontmatter `datasets:` verbatim; `()` if the key is absent |
| `base_model` | tuple[str] | frontmatter `base_model` (str or list) |
| `base_chain` | tuple[CardFacts] | resolved `braindecode/` parents |
| `unresolved_base` | tuple[str] | external parents |
| `weights` | tuple[str] | API `siblings` matching `*.safetensors|*.bin|*.pt|*.pth|*.ckpt` |
| `tags` | tuple[str] | frontmatter `tags` (keeps `deprecated`) |
| `training_section` | bool | marker `<!-- braindecode:training-data -->` present |
| `rows` | tuple[Row] | table rows: `id` (backticked token in cell 1), `description` (cell 2, links stripped), `stage`, `modality`, `is_private` (id starts with `private:`), `subset_ids` (regex `NEMAR \[((?:nm\|on)\d{6})\]\([^)]*\) holds a subset`) |
| `notes` | tuple[str] | bullet text after the table, verbatim |
| `incomplete_list` | bool | a note starting with `**Incomplete list.**` |
| `nonrelease_terms` | tuple[(row_id, term)] | case-insensitive match in row descriptions of: `private`, `not released`, `proprietary`, `in-house`, `on request`, `self-collected` |
| `outside_mentions` | tuple[(alias, line_no)] | target aliases found **outside** the frontmatter and training-data section (informational only) |

**Format drift is an error, never a silent GREEN.** If the marker is present but the table header is not exactly
`` | `datasets:` id | Dataset | Stage | Modality | ``, the parser raises `CardFormatChanged` (NC-E015).

### 2.3 Canonical dataset alias map (`src/eeg_nullcheck/fm/aliases.yaml`)

- **Canonical key:** the MOABB class name for MOABB datasets, or the OpenNeuro accession for OpenNeuro datasets.
- **Matching:** exact token equality after `casefold()`. **Never substring matching.** For example, `BCIC-IV-1` must
  never match `BCIC-IV-2a`, and `BNCI2014_001` must never match `BNCI2014_004`.
- **Evidence:** every alias cites where it was verified. An alias without evidence is not added.

| Canonical | Relation | Ids | Evidence |
|---|---|---|---|
| `ds004504` | same | `ds004504` | SPEC §6 (OpenNeuro snapshot 1.0.9). The derived NEMAR id `on004504` was removed by the owner (2026-12-19, Q3): no card lists it |
| `BNCI2014_001` | same | `BNCI2014_001`, `nm000139` | `STEEGFormer-base@150c4156` row "nm000139 … BCI Competition IV dataset 2a … MOABB BNCI2014_001"; `mirepnet-pretrained@34af751b` note |
| `Lee2019_MI` | same | `Lee2019_MI`, `nm000338` | SPEC §6 / NC-34; `signal-jepa@d7ce10fd` row "nm000338 … MOABB Lee2019_MI" |
| `Lee2019_MI` | same_cohort | `Lee2019_ERP`, `nm000323`, `Lee2019_SSVEP`, `nm000273` | `signal-jepa@d7ce10fd`: "Lee2019 subjects 1-40, all three paradigms pooled", so subject numbering is shared across paradigms |
| `TUEG` | contains | `TUAB`, `TUEV`, `TUSZ`, `TUAR`, `TUSL`, `TUEP` | umbrella note in `cbramod-pretrained@f97752d7` and `braindecode-bendr@c8065b74` (schema support; no census dataset uses it) |
| *(listed id)* | subset_of | `nm000126` ⊂ `Wang2016`, `nm000166` ⊂ `M3CV`, `nm000238` ⊂ `SparrKULee` | parsed from descriptions at run time (`subset_ids`), not stored in the map |

- **`BCIC-IV-2a` is not mapped yet.** No fetched training-data section uses it as an id; EEGPT uses it only in
  downstream prose. Adding it is Q3.
- **Tier-2 census datasets** (§5.1) get map rows only after their verification ticket.

### 2.4 Verdict rules (conservative; worst triggered state wins)

Every alias set for the target T is checked against every evidence id. Evidence ids are the union of `datasets:`, the
table `id`s, `subset_ids`, and the same fields of every resolved `base_chain` card.

| State | Trigger (any one) | Card reason text |
|---|---|---|
| **N/A** | the repo has no weight files in `siblings` (architecture-only card) | "no pretrained weights in this repo" |
| **RED** | (R1) a `same` alias of T is an evidence id; (R2) an evidence id `contains` T; (R3) an evidence id is a `subset_of` T | "T is declared in this model's training data (`<id>`, stage `<stage>`)" |
| **AMBER** | (A1) a `same_cohort` alias of T is an evidence id; (A2) any `private:` row; (A3) any `nonrelease_terms`; (A4) `incomplete_list`; (A5) no training-data section, or empty `datasets:`; (A6) any `unresolved_base`; (A7) any card in `base_chain` would be AMBER | "the declared training data is incomplete or unverifiable: <list of triggers>" |
| **GREEN** | weights present, a training-data section with ≥ 1 row, every row parsed, no trigger above, every `base_chain` card GREEN | "T is not in this card's declared training data" |

- **Free-text granularity never downgrades RED.** Notes such as "subjects 1-40" or "training session only" are shown
  verbatim on the card. P7 does not parse them into partial-clean verdicts (possible later ticket, Q4).
- **`outside_mentions` never changes the state.** EEGPT's downstream `BCIC-IV-2a` prose is listed as information only.
- **Non-claims, printed on the P7 card and in JSON:**
  - GREEN means "T is not in this model card's declared training data", **not** "these weights never saw T". This
    mirrors the cards' own wording.
  - RED means the declared training data includes T or a superset of it. It does not show that a downstream score is
    invalid, and it names no paper.
- **P7 states reuse the locked `core.verdicts.State` / `Verdict`** (imported, not edited).
- **P7 stays outside `verdicts.summary`:**
  - Locked SPEC §4.3 defines the summary as the worst of P1–P6.
  - P7 is reported in its own panel and in the census.
  - Whether P7 joins the summary is Q5.

### 2.5 Pre-registered expected verdicts (from Table 1 card text; P7 must reproduce these on the fixtures)

| Card | D-A `ds004504` | D-B `BNCI2014_001` | D-C `Lee2019_MI` (s1–10) | Triggers |
|---|---|---|---|---|
| `labram-pretrained@c644177b` | AMBER | AMBER | AMBER | A2, A3, A4 |
| `eegpt-pretrained@219dd7b2` | GREEN | GREEN | GREEN | — (D-B: `outside_mentions` only) |
| `signal-jepa@d7ce10fd` | GREEN | GREEN | **RED** | R1 nm000338 (+A1 nm000323, nm000273) |
| `STEEGFormer-base@150c4156` | AMBER | **RED** | AMBER | R1 nm000139; A2, A3 |
| `mirepnet-pretrained@34af751b` | GREEN | GREEN | **RED** | R1 nm000338 |
| `cbramod-pretrained@f97752d7` | GREEN | GREEN | GREEN | — |
| `braindecode-bendr@c8065b74` | GREEN | GREEN | GREEN | — |
| `ZUNA@5643b36d` | AMBER | AMBER | AMBER | A4, A6 |
| `biot-pretrained-six-datasets-18chs@ea9660f7` | AMBER | AMBER | AMBER | A3 (PREST "private", IIIC "on request"), A7 via parent |
| `neurorvq-eeg-pretrained@56ce74ce` | AMBER | AMBER | AMBER | A2, A3 |
| `EEGX@c5920117`, `samba-2s-pretrained@8bec15ce` | AMBER | AMBER | AMBER | A5 (+A6 for SAMBA) |
| `Labram@01481736`, `REVE@8d9dc98c` | N/A | N/A | N/A | no weights |

### 2.6 Outputs

- `audit_card(repo, target, mode="live"|"offline")` returns a `ProbeResult("P7", Verdict, metrics=…)`.
- `metrics` holds the full `CardFacts` JSON, the triggered rules with the evidence id and row, and the non-claim text.
- It is written to `p7-contamination.json` next to the report (schema `nullcheck-p7/1`).
- The HTML panel is in Q5.

### 2.7 Offline fixture tests (real snapshots, no network)

- **Fixtures** (Q2): `tests/fixtures/hf_cards/<repo>@<sha12>/README.md` and `api.json`. These are the exact bytes
  fetched, with the SHA-256s from Table 1.

**`tests/unit/test_p7_cards.py`:**
1. Each fixture's README SHA-256 and `api.json` `sha` equal the recorded values. A fixture cannot change silently.
2. Golden `CardFacts` per fixture: datasets, private rows, `incomplete_list`, `nonrelease_terms`, weights,
   `base_model`, and `outside_mentions` (EEGPT D-B).
3. The full §2.5 verdict matrix: 3 targets × 14 cards = 42 asserted states.
4. Error paths, built on **copies of real fixtures** edited in `tmp_path` (the NC-E rule):
   - table header renamed → `CardFormatChanged`;
   - `api.json` `datasets` changed → `CardRevisionMismatch`;
   - `datasets:` key removed → AMBER (A5);
   - training-data marker removed → AMBER (A5);
   - weight files removed from `siblings` → N/A.
5. The URL allowlist rejects `raw/<sha>/`, other namespaces, `http://`, and `/resolve/` (weights) with
   `CardNotAllowlisted`.
6. Offline mode under the `offline()` guard opens no socket.

**Live check:** `audit_card(..., mode="live")` runs only from the census script (§5) and never from pytest.

---

## 3. Module B: frozen-embedding audit bridge

### 3.1 Data flow (three steps, two environments)

1. **Export (`.venv`, Mac).**
   - Call: `fm.embeddings.export_container(ds, out_dir)`.
   - It writes exactly the bytes the audit will see, so hashes match by construction. The GPU host never rebuilds the
     container: a different numpy/scipy/BLAS would change the float bits of `resample_poly`/`sosfiltfilt` output.
2. **Extract (separate env with torch + braindecode; GPU or CPU).**
   - Call: `scripts/extract_fm_embeddings.py --export <dir> --repo braindecode/<r> --revision <sha> --out <npz>`.
   - Inputs: the export, numpy, torch and braindecode. It imports nothing from MNE or MOABB.
3. **Audit (`.venv`).**
   - `fm.embeddings.verify(npz, ds)` checks provenance and the hash bijection **before** `audit()`, uncaught.
   - Then `estimator = fm.embeddings.make_fm_lr(npz, npz_sha256, seed)` is passed to the locked `audit()` or to the v2
     harness (§4).

### 3.2 Container export (`<dir>/`, written with `np.lib.format.open_memmap`, streaming, no second RAM copy)

| File | Content |
|---|---|
| `eeg.npy` | `ds.eeg`, `<f8`, (n, n_eeg, n_task) |
| `eeg_pre.npy`, `pre_valid.npy` | if present (invalid windows stay NaN, NC-20) |
| `epoch_sha256.npy` | `|S32` raw digests: `sha256(np.ascontiguousarray(ds.eeg[i], "<f8").tobytes())` |
| `pre_sha256.npy` | same over `eeg_pre[i]` for valid `i` |
| `export.json` | `schema: nullcheck-fm-export/1`, `container_sha256` (SHA-256 over the concatenated task digests, pre digests, `y` as UTF-8 JSON, and `meta[subject, session, run, trial_index_in_run]` as JSON), `ch_names`, `sfreq` (250.0), `line_freq`, `dataset_id` (canonical, §2.3), `ds.provenance` (source-file SHA-256s), `file_sha256` per `.npy` |

### 3.3 Embedding `.npz` schema (`np.savez`, uncompressed; loaded with `allow_pickle=False`; no object arrays)

| Key | dtype / shape | Meaning |
|---|---|---|
| `embeddings` | `<f4` (n, d) by default; `<f8` allowed (used by the §3.7 equivalence test) | row i = embedding of container epoch i |
| `epoch_sha256` | `|S32` (n,) | must equal the export's `epoch_sha256` element-wise |
| `pre_embeddings` | `<f4` (n_pre_valid, d), or (0, d) | P5 windows |
| `pre_sha256` | `|S32` (n_pre_valid,) or (0,) | |
| `provenance` | 0-d `<U` JSON string | see below |

`provenance` JSON (schema `nullcheck-fm-embeddings/1`):

- `container`: `{container_sha256, export_json_sha256, dataset_id, n_epochs, n_pre_valid, ch_names}`.
- `model`: `{hf_repo, hf_commit_sha, card_readme_sha256, weights_file, weights_sha256, class, init_kwargs, braindecode_card_datasets}`.
  - `braindecode_card_datasets` comes from `model.card_data.datasets`, which the card says `from_pretrained` fills. It
    must equal P7's `CardFacts.datasets` for the same SHA.
- `preprocessing`: an ordered list of **epoch-local** ops, each with its parameters. Examples:
  - `channel_map` (container channel → model channel; missing channels are listed, never zero-filled);
  - `scale` (V → µV factor);
  - `resample_poly` (`up`, `down`, `padtype="line"`): 250→200 is 4/5, 250→256 is 128/125, 250→128 is 64/125;
  - any model-required per-window normalisation, as named in the card.
- `extraction`:
  - `layer` (module path, read from the loaded model);
  - `pooling` (e.g. `mean_all_tokens`);
  - `d`, `dtype`, `device`, `torch.use_deterministic_algorithms` (True), `batch_size`, `eval_mode` (True),
    `no_grad` (True).
- `pre_window`: `{supported: bool, reason}`. `supported` is False when the model rejects 325-sample windows.
- `software`: python, numpy, scipy, torch, braindecode, safetensors and CUDA/MPS versions.
- `extractor`: `script_sha256` and `git_sha`.
- `created_utc`: stripped in determinism checks.
- **The file's own SHA-256** goes into `<npz>.sha256` and into every report/census provenance that uses it.

**Pre-registration of extraction choices:**
- `layer` and `pooling` for each model are fixed in `src/eeg_nullcheck/fm/models.yaml` before any FM score is
  computed.
- One setting per model, never tuned on a census result.
- `d` and the layer path are read from the loaded model, never typed by hand.

### 3.4 How the frozen embeddings flow through locked P1–P6 (no locked file touched)

**Estimator:** `make_pipeline(FrozenEmbedding(npz_path, npz_sha256), StandardScaler(), make_lr(seed))`.
- `make_lr` is the locked default `LogisticRegression(lbfgs, C=1.0, max_iter=1000)` from `pipelines.py` (imported).
- This is a standard linear probe on frozen features.

**`FrozenEmbedding`** (`TransformerMixin, BaseEstimator`):
- `fit` is a no-op.
- `transform(X)` hashes each epoch's `<f8` bytes and returns the stored row as float64.
- It is clonable: its params are two strings.
- The loaded table is shared across clones through a module dict keyed by `npz_sha256`, so it is held in RAM once.
- It is not in `pipelines.STATELESS_TYPES`, so `cache_plan` treats the whole pipeline as the supervised tail. Every fold
  and permutation refits it, which is correct and cheap.

| Probe | What happens | Locked code path |
|---|---|---|
| P1 | unchanged (no estimator) | `p1_split.run` |
| P2 | linear probe refit under the honest split | `p2_resplit.run` |
| P3 | identity features = `estimator[:-1]` = embedding + scaler (SPEC §4.1), so subject-ID accuracy is measured **on the FM embeddings** | `p3_identity.run` |
| P4 | unchanged (no EEG) | `p4_time.run` |
| P5 | `FrozenEmbedding` looks up `pre_sha256`. If `pre_window.supported` is False, `transform` raises a plain `ValueError` with the stored reason, and P5 reports `SKIPPED (estimator raised …)` (SPEC §2.1 contract) | `p5_prestim.run` |
| P6 | estimator-independent; only the verdict uses the FM headline. The null is shared with every other estimator on the dataset (§4) | `p6_nonneural.run` |

**Why verification must come first:**
- Locked P5 catches **every** `Exception` (`p5_prestim.py:45`).
- A hash or provenance mismatch raised inside `transform` during P5 would become a SKIPPED instead of stopping the run.
  CLAUDE.md §1 forbids that.
- So `verify()` runs before `audit()` and raises `EmbeddingProvenanceError` (NC-E016), uncaught, in any of these
  cases:
  - the npz SHA-256 ≠ the expected value;
  - `container_sha256` ≠ the container being audited;
  - any container epoch digest is missing from `epoch_sha256`;
  - any valid pre-window digest is missing while `pre_window.supported` is True;
  - `model.hf_commit_sha` ≠ the P7 card SHA used in the same run.
- After `verify()` passes, a task-window lookup miss is impossible.
- Duplicate digests (byte-identical epochs) are allowed: they map to identical rows. They are counted and reported.

### 3.5 Embedding Subject-Fingerprinting Ratio (ESFR; context metric, no verdict)

```
ESFR(FM) = (A_id(FM)  - c_id) / (A_id(ref) - c_id)
```

- `A_id`: P3 `subject_id_accuracy`. `c_id`: P3 `subject_id_chance`. Both are read from the locked P3 output JSON of two
  audits with the same dataset, user split and seed.
- **FM** uses the `make_fm_lr` estimator.
- **ref** uses `psd-lr`, whose feature steps are P3's own default identity features (SPEC §4.1).
- **Reading:** > 1 means the FM embedding carries more subject identity than log-PSD features under the same identity
  model. < 1 means less.
- **N/A if:**
  - `A_id(ref) − c_id ≤ 0.05`, an unstable denominator (the same 0.05 as the NC-13 near-chance guard);
  - or either P3 reports `subject_id: "not applicable to per-subject models"`. That is the case on D-B/D-C under the
    auto `fit_scope=per-subject` (`p3_identity.py:59`), so ESFR covers D-A only unless Q6 approves a pooled-scope run.
- **Computed by** `fm/embeddings.py::esfr(report_fm, report_ref)`, a pure function over two JSONs that re-checks dataset,
  split and seed equality.
- **No threshold or verdict** until the owner pre-registers one (Q7).

### 3.6 Extractor constraints (`scripts/extract_fm_embeddings.py`)

- **The AST gate scans `scripts/`, so the extractor must pass R1–R5:**
  - no `.filter`, `.resample`, `.notch_filter` or `.apply_hilbert` calls; resampling uses `scipy.signal.resample_poly`;
  - no RNG draws, and no `torch.rand*`, because R2 matches draw-method names;
  - no identifiers containing banned stems (e.g. no `dummy_input`).
- It runs `ruff check` like every script. mypy covers `src/` only, so the torch import never reaches `.venv` type
  checks.
- **Determinism:** `model.eval()`, `torch.no_grad()`, `torch.use_deterministic_algorithms(True)`. CPU extraction is
  bit-reproducible on one host. GPU/MPS results are recorded with `device` and are not claimed to be bit-identical
  across devices. Audits are deterministic **given** the npz.
- **Channel compatibility:**
  - The channel map is checked per (model, dataset) from the model's documented `chs_info` / expected channels.
  - An incompatible pair raises, and the census records `SKIPPED (channel map)`. Channels are never zero-filled or
    invented.
- **Weights:** downloaded from `https://huggingface.co/braindecode/<repo>/resolve/<sha>/<file>` and SHA-256 recorded.
  **This URL is not on the CLAUDE.md §9 allowlist (Q1).**

### 3.7 Tests (`tests/realdata/test_fm_bridge.py`, fail-hard, real data)

1. **Export round-trip on BNCI s1:** every digest equals a recomputation from `build_moabb`. `container_sha256` is
   stable across two builds.
2. **Bridge equivalence:**
   - Make an npz whose `embeddings` are a **deterministic real-data feature map**: the locked `psd-lr` feature steps
     (`EpochBandpass` → `LogPSD`) applied to the same real epochs, flattened.
   - This is a real feature, not invented data.
   - The npz is stored as `<f8`, so no float32 rounding enters.
   - `audit(ds, make_fm_lr(npz))` must equal `audit(ds, Pipeline([psd steps…, StandardScaler, LR]))` on P1–P6.
     Timestamp and runtime are stripped.
   - **Comparison:** exact equality of predicted labels per fold, and of every report number derived from them. This
     matches the comparison `test_engine_equivalence.py::test_cached_equals_plain` uses between the cached and
     full-refit paths.
   - This proves the lookup path adds nothing.
3. **Error paths (copies of real exports in `tmp_path`):** one epoch digest flipped, npz SHA altered, `container_sha256`
   altered → `EmbeddingProvenanceError`, raised before `audit()`.
4. **`.venv` purity:** `importlib.util.find_spec("torch")` and `find_spec("braindecode")` are `None`, and no
   `import torch|braindecode` appears under `src/` (AST).

### 3.8 As implemented (Module B, 2026-12-19; owner instructions of the same day)

Where the code differs from §3.1–§3.7, the code is listed here; nothing below changes a locked file.

| Item | §3 text | Implemented |
|---|---|---|
| Test files | `tests/realdata/test_fm_bridge.py` | `tests/unit/test_fm_embeddings.py` (data-free) and `tests/realdata/test_fm_embeddings_real.py`, as the owner named them |
| `container_sha256` | SHA-256 over task digests, pre digests, `y`, meta | Composed: schema line, the v2 `dataset_sha256` (eeg, aux, y, subject/session/run, line_freq, label_scope), `ch_names`, `sfreq`, `n_epochs`, task digests, packed `pre_valid` mask, valid-window digests |
| Export of P5 windows | `eeg_pre.npy` + `pre_valid.npy` | `eeg_pre.npy` holds valid windows only (the extractor never reads NaN) plus `pre_index.npy`; the mask is inside `container_sha256` |
| Task-digest check | every container digest present in the npz | Stricter: the npz digests equal the container's epoch for epoch, in order (owner: "epoch-for-epoch") |
| Layer and pooling | per model in `models.yaml` | One setting for every model: braindecode's `model(x, return_features=True)["embedding"]`, fixed in `models.yaml` |
| Extraction checks | §3.6 | Also: the README at the pinned revision must equal the P7-pinned SHA-256; every parameter outside `final_layer` must come from the checkpoint (braindecode's load record); exact version pins (`scripts/fm_extract_requirements.txt`) |
| Channel map | checked per (model, dataset) | `models.yaml` mode `any` / `vocabulary` / `template`; never interpolated, zero-filled or renamed; a failed template writes `.skipped.json` (exit 3) |
| ESFR inputs | two P3 outputs | `esfr(task_fm, task_ref, id_fm, id_ref)`. The task reports give the headline accuracy (auto scope). The identity reports give subject-ID accuracy: the task report itself when its P3 measured it (D-A), else a P3-only `fit_scope="pooled"` run (Q6), labelled as a pooled representation diagnostic |
| ESFR CIs | none specified | Paired subject bootstrap with the locked `subject_bootstrap`, B and CI percentiles from `locked.yaml`, stream key `("ESFR", "bootstrap")`; no CI when any draw has `A_id(ref) - chance <= near_chance_delta` |
| One-subject containers | not specified | No pooled identity run (subject ID needs two subjects); ESFR reports N/A |
| Export script | `fm.embeddings.export_container` | Plus `scripts/export_fm_container.py`, which builds from `configs/demo/*.yaml` exactly as the v1 CLI does |

Owner questions raised by the implementation (Q13–Q16: input units, pretraining preprocessing, channel template,
10-20 name synonyms) were answered on 2026-12-19 (`docs/FM_EXTRACTION.md` §7). `models.yaml` is
`owner_status: approved`: µV with a recorded `unit_source`, no extra preprocessing, MIRepNet SKIPPED without
interpolation, and the IFCN 1991 synonyms T3/T4/T5/T6 → T7/T8/P7/P8 as the only renaming, logged per file and
re-checked by `verify()`.

---

## 4. Dataset-level P6 null cache and live `stderr` progress (v2 harness, `src/eeg_nullcheck/fm/harness.py`)

### 4.1 Why

P6 dominates audit time on D-A. Measured in the committed demo JSONs (`probes.P6.runtime_s` vs the sum over probes):

| Report | P6 runtime_s | All probes | n_epochs |
|---|---|---|---|
| `results/demo/ds004504/psd-lr/nullcheck-report.json` | 13526.8 | 13799.7 | 26888 |
| `results/demo/ds004504/ts-lr/nullcheck-report.json` | 23421.0 | 23603.7 | 26888 |
| `results/demo/lee2019_mi/ts-lr/nullcheck-report.json` | 1072.1 | 1453.7 | 4000 |
| `results/demo/bnci2014_001/ts-lr/nullcheck-report.json` | 243.2 | 401.6 | 2592 |

- **P6's score, p and null do not depend on the estimator.** Its features are LogPSD on `eeg`/`aux`, with a fixed tail.
  RUNLOG Day 8 records P6 identical across ts-lr and psd-lr.
- **Only the P6 verdict reads the headline.** So every additional model on D-A would otherwise repeat the same 200
  permutations.

### 4.2 Hook point: options considered

| Option | Touches locked files? | Verdict |
|---|---|---|
| Edit `probes/p6_nonneural.py` / `engine.py` | yes | forbidden |
| Monkeypatch `probes.audit.Engine` or `Engine.permutation_null` at runtime | no edit, but silently changes the behaviour of a locked call path | rejected: not auditable |
| Re-implement P6 outside `probes/` | no | rejected: a second P6 implementation could drift from the locked one |
| **Engine subclass + explicit harness (recommended)** | no | locked `p6_nonneural.run` computes everything; only the null source changes; the result is bit-identical (tested) |

**Recommended design:**
- `CachingEngine(Engine)` overrides one method, `permutation_null`.
  - For `probe.startswith("P6/")` with a cache configured: it looks up the null by key (§4.3).
  - On a miss, it computes the null by calling the locked module-level `engine._perm_one` through
    `joblib.Parallel(return_as="generator")`. This yields per-permutation progress (§4.5). It then writes the cache
    atomically.
  - Every other probe gets the same generator-based computation (progress only, no caching).
- `fm.harness.run_audit(ds, estimator, …, p6_cache_dir=None, progress=True)` mirrors locked `audit()` line for line:
  1. call the locked `build_context`;
  2. swap `ctx.engine` for a `CachingEngine` with the same `seed`, `n_jobs`, `cache_dir` and `record_fits`;
  3. call the locked `compute_headline`;
  4. call the locked `PROBES[name](ctx)` for each requested probe;
  5. call the locked `verdicts.summary`;
  6. assemble the locked `AuditResult` exactly as `audit()` does.
- `audit()` is hash-locked, so the mirror cannot drift silently. A real-data equivalence test (§4.7) pins it.
- Cache hit/miss, the key and the cache-file SHA-256 go to a sidecar `v2-provenance.json`. They are never put into the
  locked `AuditResult` schema.
- **Owner check (Q8):** the harness imports the private name `_perm_one` from the locked `engine.py`. The alternative,
  overriding without per-permutation progress, keeps the locked method body untouched but gives probe-level progress
  only.

### 4.3 Cache key (exact)

```
key = sha256(canonical_json({
  "dataset_sha256": D,      # see below
  "split_hash":     S,      # see below
  "seed":           ctx.seed,
  "n_perm":         n_perm,
  # namespace fields, proposed additions (Q9): without them a stale null could be served
  "family":         probe.split("/", 1)[1],          # eog | emg | eeg_high
  "oracle":         sha256(locked.yaml bytes + eval/LOCK.sha256 bytes),
  "versions":       [eeg_nullcheck, numpy, scipy, scikit-learn] versions,
}))
```

- **`dataset_sha256` (D):** SHA-256 over the P6 inputs and the permuter's inputs:
  - for each of `eeg` and every `aux[k]` (sorted `k`): name, shape, dtype and the C-contiguous `<f8` bytes;
  - `y` as UTF-8 JSON;
  - `meta[subject, session, run]` as JSON;
  - `line_freq`;
  - `label_scope`.
  - Computed once per container, streamed in `L1_CHUNK` epochs: about 2.04 GB read on D-A, with no copy.
- **`split_hash` (S):** SHA-256 over `fit_scope`, then for each fold in order: `name`, `train` as `<i8` bytes, `test` as
  `<i8` bytes.
  - It is read from the `FoldFeatures.fold` objects passed to `permutation_null`, so it is the split actually used.

### 4.4 Storage, atomicity, integrity

- **Entry:** `<p6_cache_dir>/p6null_<key[:32]>.npz` holding `null` (`<f8`, (n_perm,)), `n_warn` (int) and `key_json`
  (the full pre-image).
- **Atomic write:** write to `*.tmp.npz`, `fsync`, then `os.replace`.
- **On every hit:**
  - check that `key_json` equals the recomputed pre-image;
  - recompute permutations `k = 0` and `k = 1` with the locked `_perm_one` and require bit-equality with
    `null[:2]` (about 1 % of the cost).
  - On mismatch, raise `NullCacheCorrupt` (NC-E017). The run stops and the entry is never silently recomputed.
- **The returned `(null, n_warn)` is identical to the locked method's return value.** The ConvergenceWarning counts that
  P6 reports therefore stay exact.

### 4.5 Live `stderr` progress (never in JSON, so determinism is unaffected)

- **Probe events:** `[nullcheck 12:01:07] P6/eeg_high start (n_perm=200, cache MISS)` and
  `… P6 done 3h45m02s`.
- **Per permutation, at most one line every 5 s:**
  `[nullcheck] P6/eeg_high perm 37/200  elapsed 41m10s  rate 66.8 s/perm  ETA 3h01m27s`.
  The ETA uses the mean of completed permutations.
- **Census unit events:** see §5.5.
- **Output channel:** `sys.stderr`, flushed. `progress=False` silences it, and the census logs it with `tee`.

### 4.6 RAM on the 8 GB Mac (`hw.memsize` = 8589934592)

**Measured peak footprints** (`/usr/bin/time -l`, Day-8 logs):

| Dataset | Log | Peak (psd-lr) | Peak (ts-lr) | Notes |
|---|---|---|---|---|
| D-A | `results/demo/ds004504_day8.log` | 7061821176 B | 7038080688 B | |
| D-B | `results/demo/day8_db_dc.log` | 2152253528 B | 1974044688 B | |
| D-C | `results/demo/day8_db_dc.log` | 18097812968 B | 17956386184 B | above physical RAM, i.e. swapping; cause not attributed in this plan |

**Added by v2, arithmetic estimates (to be measured the same way):**
- **P6 cache entry:** n_perm × 8 B = 1.6 KB per family. A hit removes the 200 refits but not the container.
- **`FrozenEmbedding` table:**
  - stored float32: n × d × 4 B. D-A (n = 26888): 21.5 MB at d = 200, 110 MB at d = 1024.
  - transient float64 output: up to 2× that.
  - digest dict: about 4 MB.
- **Digesting cost:** each fold/permutation transform hashes its inputs.
  - P5 on D-C hashes about 4000 × 62 × 325 × 8 B ≈ 0.64 GB per pass, 5 passes per permutation (4 train + 1 test).
  - At ~1.5–2 GB/s SHA-256, 200 permutations take roughly 5–7 min. Acceptable; measured in the timing harness.
- **`dataset_sha256`:** streamed, no extra copy.
- **Expected peak with the bridge:** D-A about the measured 7.0 GB + ≤ 0.35 GB, which is near the limit.

**Rules for 8 GB:**
- `n_jobs=1` (loky workers memmap features but each holds its own tail fits);
- `cache_dir` set (the L1 LogPSD features become read-only memmaps);
- one container in memory at a time (§5.5);
- the census refuses `n_jobs > 1` when `hw.memsize < 16 GiB` unless `--allow-parallel` (Q10: new flag on a new script).

### 4.7 Tests (`tests/realdata/test_v2_harness.py`, BNCI s1)

1. `run_audit(ds, cache=None)` equals locked `audit(ds)` bit-for-bit (`_strip` as in `test_audit_real.py`).
2. **Cold cache vs warm cache:** identical `to_dict()`. The warm run's P6 refit count is 0, checked through
   `record_fits` / a call counter on `_perm_one`.
3. A cache built with `n_jobs=1` and read with `n_jobs=2` gives identical results (NC-26 parity).
4. **Error path:** a real cache entry copied to `tmp_path` with one null value altered → `NullCacheCorrupt`.
5. A different `n_perm`, `seed` or fold list → a different key (no false hit).

---

## 5. Module C: "The EEG Shortcut Tax" census (`scripts/shortcut_census.py`)

### 5.1 Datasets

**Tier 1 (verified in v1.0; no new verification):**

| Id | Dataset | Builder | Claim (auto) |
|---|---|---|---|
| D-A | OpenNeuro `ds004504` 1.0.9, A vs C, 2.0 s | `from_bids` | cross-subject |
| D-B | `BNCI2014_001` left vs right | `from_moabb` | cross-session |
| D-C | `Lee2019_MI` subjects 1–10, left vs right | `from_moabb` | cross-session |

**Tier 2 candidates (not verified; each needs its own owner ticket before use):**

- **What a ticket requires:** a Day-1-style verification (cue offset, aux channels, line_freq, licence, manifest
  SHA-256, disk size). Also an owner amendment to CLAUDE.md §7 / SPEC §2.3, because `--moabb` and `from_moabb` accept
  only two datasets today (NC-E009).
- **Selection rule:** each candidate gives a contrast in §2.5-style P7 status. Nothing about these datasets beyond the
  card rows is asserted here.

| Candidate (MOABB) | NEMAR id (card evidence) | Why it is informative |
|---|---|---|
| `BNCI2014_004` | nm000135 (`STEEGFormer-base`) | RED for STEEGFormer, but explicitly **not** used by MIRepNet: a within-dataset clean/contaminated contrast |
| `Cho2017` | nm000245 (`STEEGFormer-base`, `mirepnet-pretrained`) | RED for two MI foundation models |
| `Schirrmeister2017` | nm000172 (`eegpt-pretrained`, `STEEGFormer-base`) | RED for EEGPT, which is GREEN on all Tier-1 datasets |
| `PhysionetMotorImagery` | on004362 (`labram-pretrained`, `eegpt-pretrained`, `mirepnet-pretrained`, `neurorvq-eeg-pretrained`) | RED for four models |

### 5.2 Estimators

- **Classical:** the locked `ts-lr` and `psd-lr` (SPEC §3.5).
- **FM roster** (frozen embedding + locked linear probe):
  - **Selection rule:** chosen by P7 status on Tier 1, **not** by performance, and pre-registered here.
  - **Pinned:** every repo is pinned to the SHA in Table 1.
  - **Skips:** a model whose channel map fails on a dataset is SKIPPED for that cell, with the reason.

| FM | Tier-1 P7 (expected, §2.5) | Role |
|---|---|---|
| `cbramod-pretrained@f97752d7` | GREEN / GREEN / GREEN | declared-clean reference |
| `eegpt-pretrained@219dd7b2` | GREEN / GREEN / GREEN | declared-clean; RED on the Tier-2 `Schirrmeister2017` |
| `labram-pretrained@c644177b` | AMBER ×3 | incomplete-list case |
| `STEEGFormer-base@150c4156` | AMBER / **RED** / AMBER | D-B contaminated (training session in; test session = validation) |
| `signal-jepa@d7ce10fd` | GREEN / GREEN / **RED** | D-C contaminated (self-supervised, subjects 1–40) |
| `mirepnet-pretrained@34af751b` | GREEN / GREEN / **RED** | D-C contaminated (supervised MI labels); D-B explicitly excluded |

### 5.3 Comparison matrix (one row per dataset × estimator)

| Column | Source |
|---|---|
| `dataset`, `claim`, `fit_scope`, `n_subjects`, `n_epochs` | report header |
| `estimator` | `ts-lr` / `psd-lr` / `fm:<repo>@<sha12>` |
| `headline` [CI] | report `headline` |
| `honest` [CI] | P2 |
| **`shortcut_tax_pp` = P2 `gap_pp`** [paired CI] and P2 state | P2 (locked) |
| P1 state; P3 lookup state + `subject_id_accuracy`; P4 state; P5 state/score; P6 state per family | locked probes |
| `ESFR` | §3.5 (D-A only by default) |
| `P7` state + triggers | §2 (`N/A (no pretraining)` for classical) |
| `summary_state` (P1–P6) | locked `verdicts.summary` |
| `report_sha256`, `npz_sha256`, `card_sha`, `p6_cache` hit/miss | provenance |

**Read the matrix two ways:**
- **Across estimators within a dataset:** does a foundation model pay a different shortcut tax than classical decoders?
- **Within an FM across datasets:** do RED-P7 cells differ from GREEN-P7 cells?

**No new verdict is defined over the matrix.** The census reports locked states, P7 and ESFR side by side.

### 5.4 Outputs (`results/census/`)

- `census.json`: schema `nullcheck-census/1`. Holds every matrix row plus the SHA-256 of each unit report, npz, export
  and card snapshot, and `plan_sha256`.
- `census.md`: the matrix as a Markdown table, generated from `census.json` only.
- `census.svg`: matplotlib `svg` backend.
  - Content: `shortcut_tax_pp` with CI per estimator, one panel per dataset.
  - P7 state is written as a word next to each FM label, never colour alone (SPEC §5 rule).

### 5.5 Crash-safe resumability

- **`plan.json`** is written once at start: the ordered unit list `(dataset_id, estimator_id)`, pinned SHAs, seed,
  `n_perm`, and `oracle` hash. Its SHA-256 is recorded. A resume with a different plan raises and stops, so scope cannot
  drift mid-census.
- **Unit output:** `units/<dataset>/<estimator>/nullcheck-report.json` plus `done.json`.
  - `done.json` holds the unit-key hash and the report SHA-256.
  - Both are written tmp → `fsync` → `os.replace`, and `done.json` last.
- **A unit counts as complete only if** `done.json` exists and the report's SHA-256 matches. Anything else is recomputed
  from scratch.
- **Reuse across units** goes only through content-keyed caches: the P6 null cache (§4) and the engine's L1 `cache_dir`.
- **Lock file:** `census.lock`, created with `O_CREAT|O_EXCL`, holding PID and host. A second concurrent census refuses
  to start. A stale lock is reported, not auto-removed.
- **Loop order:** dataset-major. Build or load one container, run all its estimators, release it, then move to the next.
- **Progress:** `[census] unit 7/18 lee2019_mi × fm:signal-jepa@d7ce10fd start (ETA census 5h12m)`, with the ETA from
  completed units' wall time.
- **Aggregation** (`census.json/.md/.svg`) is a pure function of the completed unit JSONs and recomputes nothing.
- **P7** runs in live mode once per (card, census). Its JSON is stored in `units/_p7/` and compared with the fixture
  SHA. A changed card SHA stops the census with `CardRevisionMismatch`; it is not silently re-pinned.

### 5.6 Pre-registration (before any FM score exists)

The pre-registration goes in a V2 gate packet and covers:
- the FM roster;
- layer and pooling per model;
- the Tier-1 datasets and the §2.5 P7 expectations;
- exploratory hypotheses with no direction, e.g. "FH1: `shortcut_tax_pp` differs between P7-RED and P7-GREEN FMs on
  the same dataset".

CLAUDE.md §6 applies:
- A surprising census cell is presumed a NullCheck bug until a hygiene audit clears it, and is written to `BLOCKED.md`
  first.
- Census output names models (repos), never papers.

---

## 6. Module D: CI action and upstream RFC outlines

### 6.1 `action.yml` (composite action at the repo root)

```yaml
name: NullCheck gate
description: Fail the job when a NullCheck report's summary (P1-P6) reaches a given state.
inputs:
  report:   {description: "Path to nullcheck-report.json", required: true}
  fail-on:  {description: "RED or AMBER", required: false, default: "RED"}
  version:  {description: "eeg-nullcheck version to verify the oracle against", required: false, default: "1.0.0"}
runs:
  using: composite
  steps:
    - uses: actions/setup-python@v5          # pinned to a commit SHA in the real file
      with: {python-version: "3.15"}
    - shell: bash
      run: python -m pip install "eeg-nullcheck==${{ inputs.version }}"
    - shell: bash
      env: {REPORT: "${{ inputs.report }}", FAIL_ON: "${{ inputs.fail-on }}"}
      run: |
        python - <<'PY'
        import hashlib, json, os, sys
        from eeg_nullcheck.config import LOCKED_CONFIG
        r = json.load(open(os.environ["REPORT"]))
        want = hashlib.sha256(LOCKED_CONFIG.read_bytes()).hexdigest()
        if r["oracle"]["locked_config_sha256"] != want:
            sys.exit("report was not produced by the locked oracle of this version")
        order = {"GREEN": 0, "AMBER": 1, "RED": 2}
        s = r["summary_state"]
        print(f"NullCheck summary: {s}; not scored: {r.get('not_scored')}")
        sys.exit(1 if order.get(s, 0) >= order[os.environ["FAIL_ON"]] else 0)
        PY
```

- **The action gates a report; it does not run an audit.** Audits need the data, which CI does not have.
- **No new CLI flag or command.** The check is inline and uses only the existing JSON fields `summary_state`,
  `not_scored` and `oracle.locked_config_sha256`.
- **The oracle hash check** stops anyone from passing CI with a report made under edited thresholds.
- **Tests (`tests/unit/test_action.py`):**
  - the inline script is extracted from `action.yml` and run on the committed `results/demo/*/*/nullcheck-report.json`
    (real reports, read-only);
  - the expected exit codes follow from each report's `summary_state`, which the test reads;
  - a `tmp_path` copy with `locked_config_sha256` altered must fail.

### 6.2 Braindecode RFC outline (`docs/rfc/braindecode_training_data.md`)

1. **Problem:** the curated `braindecode:training-data` section is human-readable markdown. P7 has to parse a table and
   free-text notes (§1.2).
2. **Proposal:** add a machine-readable frontmatter block alongside `datasets:` (key name to agree upstream), e.g.
   `training_data: [{id, stage, subjects?, sessions?, split_role?}]`, plus `training_data_complete: bool`.
   - The block would encode what notes already say in prose: Signal-JEPA subjects 1–40 / 41–47 / 48–54; STEEGFormer
     BNCI2014_001 training session / test session = validation; MIRepNet exclusions.
3. **Code backing:**
   - P7's parser and fixtures are a reference consumer.
   - A proposed `model.card_data.training_data` accessor next to the existing `model.card_data.datasets`.
   - A conformance test that runs over the hosted cards.
4. **Non-goals:** no verdicts upstream, and no naming or scoring of papers.

### 6.3 MOABB RFC outline (`docs/rfc/moabb_evaluation_hook.md`)

1. **Problem:** MOABB evaluations build splits internally, so external auditors cannot see the `(train, test, groups)`
   indices. Dataset classes do not expose NEMAR/OpenNeuro accessions uniformly. NC-34 found nm000338 only as Lee2019
   metadata.
2. **Proposal A:** an opt-in evaluation callback, `on_split(dataset, subject, session, train_idx, test_idx, metadata)`,
   that lets NullCheck P1/P2 audit a MOABB evaluation's own folds.
3. **Proposal B:** a standard accession attribute on dataset classes. This would replace P7's hand-maintained alias rows
   with an upstream source of truth.
4. **Code backing:** a minimal patch sketch against moabb 1.7.2 plus a NullCheck adapter test on BNCI2014_001.
5. **Outreach:** opening upstream issues or PRs is outward-facing, so the owner decides and sends.

---

## 7. File plan (new files only; nothing in `eval/LOCK.sha256` changes)

| File | Module |
|---|---|
| `src/eeg_nullcheck/fm/__init__.py`, `fm/contamination.py`, `fm/aliases.yaml` | A |
| `src/eeg_nullcheck/fm/embeddings.py`, `fm/models.yaml` | B |
| `src/eeg_nullcheck/fm/harness.py` | P6 cache + progress |
| `src/eeg_nullcheck/errors.py` (append only) | NC-E013 `CardNotAllowlisted`, NC-E014 `CardRevisionMismatch`, NC-E015 `CardFormatChanged`, NC-E016 `EmbeddingProvenanceError`, NC-E017 `NullCacheCorrupt` (Q11: SPEC §2.4 table patch is owner-only) |
| `scripts/extract_fm_embeddings.py` | B (torch env only) |
| `scripts/shortcut_census.py`, `configs/census/plan_v2.yaml` | C |
| `action.yml`, `docs/rfc/braindecode_training_data.md`, `docs/rfc/moabb_evaluation_hook.md` | D |
| `tests/fixtures/hf_cards/…`, `tests/unit/test_p7_cards.py`, `tests/unit/test_action.py`, `tests/realdata/test_fm_bridge.py`, `tests/realdata/test_v2_harness.py` | tests |

- **Dependencies:** none new in `.venv`. The extractor environment pins torch, braindecode and safetensors in a separate
  `requirements-fm.lock.txt`, logged in RUNLOG before it is added (CLAUDE.md §5).
- **Oracle lock:** at the V2 gate, the owner may add `fm/contamination.py`, `fm/aliases.yaml`, `fm/models.yaml` and
  `fm/harness.py` to `eval/LOCK.sha256` with `scripts/lock_oracle.py`. That script is owner-only.

---

## 8. Open decisions for the owner

- **Q1:** The extractor must download weights from `huggingface.co/braindecode/<repo>/resolve/<sha>/<file>`. This is not
  on the CLAUDE.md §9 allowlist. Options: add that exact pattern for `NC-V2-001`, or the owner runs extraction by hand.
  Pinned README fetches (`/raw/<sha>/README.md`) would also need adding. Until then, §2.1's SHA sandwich is used.
- **Q2:** Commit the fetched card snapshots now as `tests/fixtures/hf_cards/` (exact bytes, SHA-256s in Table 1)?
  Otherwise the cards may change before implementation.
- **Q3:** Add `BCIC-IV-2a` (and other naming-pattern ids with no card evidence) to the alias map?
- **Q4:** Should P7 ever use subject- or session-level card notes? Example: D-C s1–10 vs Signal-JEPA subjects 1–40;
  STEEGFormer's D-B test session used only as validation. The proposal is no for v2: RED stays RED and the notes are
  shown verbatim.
- **Q5:** Does P7 join the report summary and the HTML report (a new report section), or stay a separate panel and the
  census only (proposed)?
- **Q6:** Allow a P3-only `fit_scope="pooled"` audit on D-B/D-C so that ESFR is defined there? The deviation would be
  recorded.
- **Q7:** Should ESFR stay context-only (proposed), or get pre-registered thresholds?
- **Q8:** Is it acceptable to import the private `engine._perm_one` for per-permutation progress? If not, progress is
  probe-level only.
- **Q9:** Extend the specified cache key `(dataset_sha256, split_hash, seed, n_perm)` with `family`, the oracle hash and
  the numeric-library versions (proposed: yes)?
- **Q10:** Census flag `--allow-parallel` (new script, new flag), or a hard `n_jobs=1` on < 16 GiB machines?
- **Q11:** Error codes NC-E013–E017 and their SPEC §2.4 rows.
- **Q12:** Tier-2 datasets: approve verification tickets for any of `BNCI2014_004`, `Cho2017`, `Schirrmeister2017`,
  `PhysionetMotorImagery`? Each needs CLAUDE.md §7 / SPEC §2.3 amendments.

## 9. Proposed implementation order (one ticket per step, each on this branch, each with pytest/ruff/mypy green)

1. **A:** fixtures (Q2) → parser → verdicts → `test_p7_cards.py`. Gate: §2.5 matrix reproduced.
2. **P6 cache and progress harness → `test_v2_harness.py`.** Gate: bit-identical to locked `audit()`.
3. **B:** export → verify → `FrozenEmbedding` → `test_fm_bridge.py` (bridge-equivalence test). The extractor script is
   written but **not run** until Q1 is answered.
4. **V2 pre-registration packet (§5.6):** owner sign-off.
5. **C:** census on Tier 1. **D:** `action.yml`, then the RFC drafts.

---

## 10. Owner sign-off (Varun Bajpai, 2026-12-19, in session)

| Q | Decision |
|---|---|
| Q1 | The owner runs GPU extraction by hand (Colab/Kaggle). CLAUDE.md §9 is **not** widened. README fetches use the §2.1 SHA sandwich |
| Q2 | Approved (`5faa533`). The remaining verdict-table cards are committed so that the 42-check matrix runs fully offline. Also committed: `biot-pretrained-shhs-prest-18chs`, the `base_model` parent of the BIOT six-dataset card, which P7 resolves offline |
| Q3 | No speculative aliases. The alias map holds only observed card entries and official OpenNeuro/MOABB/NEMAR ids. `BCIC-IV-2a` is not added |
| Q4 | Accepted. Dataset-level overlap stays RED in v2. Subject, session and validation notes are printed verbatim |
| Q5 | Accepted. P7 is a separate panel and appears in the census only. The locked v1.0 `summary_state` (P1–P6) is unchanged |
| Q6 | Yes: a dedicated P3-only `fit_scope="pooled"` diagnostic on D-B/D-C defines ESFR there. It is recorded as a pooled representation diagnostic and never mixed into the within-subject headline |
| Q7 | Accepted. ESFR is context-only, with no post-hoc thresholds |
| Q8 | Yes. The v2 harness may import the locked `engine._perm_one` for live per-permutation progress, provided the bit-identical regression test against locked `audit()` passes |
| Q9 | Yes. The P6 cache key adds `family`, the locked-oracle hash and the numeric-library versions |
| Q10 | Hard `n_jobs=1` on machines with < 16 GiB. No `--allow-parallel` flag |
| Q11 | Approved. NC-E013–E017 are implemented in code and tests. The SPEC §2.4 rows are an owner edit |
| Q12 | Tier-2 datasets are deferred until Steps 1–3 are green on D-A/D-B/D-C |
