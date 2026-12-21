# V2 pre-registration packet: Module C census (NC-V2-001, `docs/V2_FM_PLAN.md` §5.6)

**Status: SIGNED by the owner, Varun Bajpai, 2026-12-20 (§8).** This packet records the plan's §9 step 4. The census (step 5) and
`scripts/shortcut_census.py` do not exist yet and will not be written until §8 is signed.

**Blind state at drafting (2026-12-20):**
- No foundation-model (FM) score exists: no accuracy, headline, `gap_pp`, P3–P6 FM metric or ESFR has been computed,
  printed or stored.
- The 15 embedding files were only hash-checked and passed through `embeddings.verify()` (container, epoch digests,
  P5 digests, P7 card, channels). Neither step computes a score.
- The classical rows are **not** blind; see §7.

**Sources:**
- Every hash, count and state below is read from `docs/V2_PREREG_MANIFEST.json` (SHA-256
  `241bc44fa47824aabbbbfafb9a570d864ac20667bc0ed5cfc68acba32dc44e40`), generated at repo `479661c`.
- That JSON was read from `~/data/nullcheck-fm/`, `src/eeg_nullcheck/fm/models.yaml`, the committed P7 fixtures and
  `src/eeg_nullcheck/core/locked.yaml`.
- Plan text: `docs/V2_FM_PLAN.md` (SHA-256 `13790e28d7d6fee58b86f1792b29f1a46b5f4ef767946e0422df915946296f58`).

---

## 1. Fixed roster, readout and estimators

### 1.1 FM roster (§5.2; chosen by P7 status, never by performance)

| Model | HF repo @ pinned revision | README SHA-256 (= P7 fixture) | Class | `init_kwargs` | Channels | Rate (Hz) | Unit (Q13) | d | §5.2 role |
|---|---|---|---|---|---|---|---|---|---|
| cbramod-pretrained | `braindecode/cbramod-pretrained@f97752d786867c45e8da6a18c22d2ed542592b6e` | `03451ee0f5d699db0eec6ea5b562de545c4d0245713533edbbcdd35b8d6f90f3` | CBraMod | `{}` | any | 200 | µV, assumed | 200 | declared-clean reference |
| eegpt-pretrained | `braindecode/eegpt-pretrained@219dd7b2d1e294007ea88b0a4dfec73b90bd2b6e` | `61787086c4ed84ff58c9404a098b170367e79e8bc5d0a1ae86982c20a3b0b348` | EEGPT | `{chan_proj_type: none}` | vocabulary | 256 | µV, assumed | 2048 | declared-clean |
| labram-pretrained | `braindecode/labram-pretrained@c644177b77f70f46705897482d5e47f91bdcdc3a` | `cd252e78f3a259d7e5fa7776fe552af893e4e1fb93d1b603a8c743bf9ff9ca64` | Labram | `{use_mean_pooling: false}` (D3) | vocabulary | 200 | µV, assumed | 200 | incomplete-list case |
| STEEGFormer-base | `braindecode/STEEGFormer-base@150c4156e07b31b095ac8c921cc7a744c94aead3` | `55dcbd852bdd8d1076cf78df1af8a274f23e23a9d8facdc8383c0280cefe8c26` | STEEGFormer | `{}` | vocabulary | 128 (D1) | µV, assumed | 768 | D-B contaminated |
| signal-jepa | `braindecode/signal-jepa@d7ce10fd888f1ea167bc587d8a9cc702c7ad9adb` | `3953406b63ec5eb2a9fe5ef8ff13860d59410a40181fd1a0adeb4cecf015e0b9` | SignalJEPA | `{channel_embedding: pretrain_aligned}` | vocabulary | 128 | µV, card | 64 | D-C contaminated |
| mirepnet-pretrained | `braindecode/mirepnet-pretrained@34af751b8acb937f30771c38d44c853bb011db79` | `475fed72276ae40560a6684fe97a7a3a162e91e6c7032d3ffe841da337bc94da` | MIRepNet | `{}` | template | 250 | µV, assumed | (none) | D-C contaminated; SKIPPED ×3 (D4) |

### 1.2 Readout, pooling and preprocessing

All of these are fixed by `src/eeg_nullcheck/fm/models.yaml` at SHA-256
`567c38c2e3477a658d5422783d87b999f4a8c0de734b09e2371faa5674670d6c` (commit `9adccd7`, `owner_status: approved`).
- **Readout (every model):** braindecode 2.1.0 `model(x, return_features=True)["embedding"]`, the mean over every
  axis except batch and features. There is no per-model layer choice (§3.8).
- **Preprocessing, epoch-local:**
  1. channel selection by name; the only renaming is IFCN 1991 T3/T4/T5/T6 → T7/T8/P7/P8 (Q16);
  2. V → µV (Q13);
  3. `resample_poly(padtype="line")` from 250 Hz to the model rate (D1, D2);
  4. float32.
- **Not applied:** band-pass, normalisation or alignment (Q14), and interpolation (Q15).
- **Extractor:** `scripts/extract_fm_embeddings.py`, with pins in `scripts/fm_extract_requirements.txt`
  (SHA-256 `1184490058047307231623af0a66668303d082201636e76117ea536e8e8ea6ab`). Every parameter outside the head
  comes from the checkpoint.

### 1.3 Estimators and oracle

- **FM rows:**
  - estimator: `make_fm_lr` = `FrozenEmbedding(npz, sha256)` → `StandardScaler` → locked
    `LogisticRegression(lbfgs, C=1.0, max_iter=1000)` (§3.4);
  - `verify()` runs before every FM audit and is uncaught (NC-E016).
- **Classical rows:** the locked `ts-lr` and `psd-lr` (SPEC §3.5).
- **Oracle:** `eval/LOCK.sha256` (`# gate: 2`, SHA-256 `9eb026041d74c72d0ab1828537e6e151ad4eac50d63894094f98aa861a3361c4`).
  `locked.yaml` SHA-256 is `d4b8fd9615dc2dcb94c6c790b32026df23085dc6a58b31dbc84ea62439f9c5f8`, and it fixes:
  - seed 20261216;
  - `n_perm_estimator` 200 and `n_perm_cheap` 1000;
  - `bootstrap_b` 10000 and CI [2.5, 97.5];
  - `near_chance_delta` 0.05.
- **Units:**
  - 21 audited units (3 datasets × (2 classical + 5 FM)), plus 3 MIRepNet rows that carry P7 only;
  - for ESFR on D-B and D-C (Q6): 12 P3-only `fit_scope="pooled"` identity runs, labelled as a pooled
    representation diagnostic:
    - **10 FM runs:** 5 FMs × 2 datasets. MIRepNet is not counted: it has no npz.
    - **2 reference runs:** `psd-lr`, the ESFR denominator (§3.5), one per dataset.

    D-A needs no pooled run: its task reports already measure subject identity.

---

## 2. Tier-1 datasets (§5.1) and expected P7 states (§2.5)

| Id | `dataset_id` | Claim (auto) | Epochs | Channels | P5 windows | `container_sha256` | `export.json` SHA-256 |
|---|---|---|---|---|---|---|---|
| D-A | `ds004504` | cross-subject | 26888 | 19 | **0: P5 unsupported** | `d2e5a6bcfaa165158b362d11133165c2a056408c01c81933b6c1b38b45028fdc` | `6fbdde760af9f2a65f7c057e4f87b2617340e20bae23ec64f5f9d4d01665b169` |
| D-B | `BNCI2014_001` | cross-session | 2592 | 22 | 2592 | `1e4d4c37fba969e81d3be2dbfc83c98c24d061a2f021a26c265f1e5cdd4af87d` | `d810e32c5dc21edd9650e941127e03ea7344186a129751499441d57e84bb80b4` |
| D-C | `Lee2019_MI` (s1–10) | cross-session | 4000 | 62 | 4000 | `4a67fe6378e5ab7ba975a19c38b41d63ed1f65a0ea5981179e66b93b453271d0` | `bcf41a3bfa16e040abe7a12400ca51de2d446aef98b8c60ac35d7586ba94fd7f` |

**D-A P5 status:**
- ds004504 is resting-state with no cue onsets, so the container has no pre-cue windows.
- Every D-A FM file records `pre_window.supported: false` ("the container has no pre-cue windows") and 0 pre rows.
- P5 is therefore SKIPPED on D-A for every estimator. The v1.0 classical reports already read
  `SKIPPED: no pre-cue windows (no cue onsets)`.

**Expected P7 states.** These are pre-registered in §2.5. Running P7 offline on the pinned fixtures reproduces all
18 cells, with the same triggers.

| Model | D-A ds004504 | D-B BNCI2014_001 | D-C Lee2019_MI |
|---|---|---|---|
| cbramod-pretrained | GREEN | GREEN | GREEN |
| eegpt-pretrained | GREEN | GREEN | GREEN |
| labram-pretrained | AMBER (A2, A3, A4) | AMBER (A2, A3, A4) | AMBER (A2, A3, A4) |
| STEEGFormer-base | AMBER (A2, A3) | **RED** (R1; A2, A3) | AMBER (A2, A3) |
| signal-jepa | GREEN | GREEN | **RED** (R1; A1) |
| mirepnet-pretrained | GREEN | GREEN | **RED** (R1), but the cell is SKIPPED (D4) |

The census runs P7 live, once per card (§5.5). A card whose SHA differs from these fixtures stops the census
(`CardRevisionMismatch`).

---

## 3. Cryptographic manifest: `~/data/nullcheck-fm/embeddings/`

Every `.npz` SHA-256 below equals its `.npz.sha256` sidecar. `verify()` accepted all 15 npz files against rebuilt
containers and the pinned P7 cards (RUNLOG 2026-12-20). Ext = extractor commit, per the `script_sha256` and
`models_yaml_sha256` recorded in each file. Ch = channels used / container channels. Pre = P5 embedding rows. All 15
files were extracted on a Tesla T4.

| File | SHA-256 | d | Ch | Pre | Rate, `sfreq_source` | Ext |
|---|---|---|---|---|---|---|
| `ds004504__cbramod-pretrained@f97752d78686.npz` | `c8e9966f67a524f689c2009e23d9d322f069aca87e0361f692c1368d8b03313a` | 200 | 19/19 | 0 | 200, fallback | `096f865` |
| `ds004504__eegpt-pretrained@219dd7b2d1e2.npz` | `f247379dafa6ae988f5ca34e0f043297527a80567f7442ffc1f1385f93d7786a` | 2048 | 19/19 | 0 | 256, config (not recorded) | `781de88` |
| `ds004504__labram-pretrained@c644177b77f7.npz` | `0813205b4f7283e7a9e189f6146be07e0c9b4ace298431d9df8786656a1ebf13` | 200 | 19/19 | 0 | 200, fallback | `9adccd7` |
| `ds004504__STEEGFormer-base@150c4156e07b.npz` | `c5d4f79ddb3aa42322b07c65ea7fb5f3f4eeb8e4fbf22d5587daa18539a55835` | 768 | 19/19 | 0 | 128, fallback | `096f865` |
| `ds004504__signal-jepa@d7ce10fd888f.npz` | `61895a7153f0bdd1202490b2c9ee318a919d7714285742f9aafccafaccfad60b` | 64 | 19/19 | 0 | 128, config (not recorded) | `781de88` |
| `BNCI2014_001__cbramod-pretrained@f97752d78686.npz` | `00f236658ce8858f18845d86d04bce4fd40f960cef91334780fcadacf6897403` | 200 | 22/22 | 2592 | 200, fallback | `096f865` |
| `BNCI2014_001__eegpt-pretrained@219dd7b2d1e2.npz` | `10bad4371d6ef9693ae300caed5e609eae0affc48b152d831e336d7e19f3dd61` | 2048 | 22/22 | 2592 | 256, config (not recorded) | `781de88` |
| `BNCI2014_001__labram-pretrained@c644177b77f7.npz` | `2990d8ac7aa6e6d3107594553f277d322124c20ea7700cbc07b727d49ddbcf88` | 200 | 22/22 | 2592 | 200, fallback | `9adccd7` |
| `BNCI2014_001__STEEGFormer-base@150c4156e07b.npz` | `4de800c5ee021d000675f429f088d13aa1e1784dc28397f4adb55d0c41ebe725` | 768 | 22/22 | 2592 | 128, fallback | `096f865` |
| `BNCI2014_001__signal-jepa@d7ce10fd888f.npz` | `2e1ab0bd0746a04a702a74aca02da4313a2e5129fcca516eb7e70fa231cb3e18` | 64 | 21/22 | 2592 | 128, config (not recorded) | `781de88` |
| `Lee2019_MI__cbramod-pretrained@f97752d78686.npz` | `980edc6e48fd31d0beb397ada0e49ba38c4a10f537d5e51e68847ed85a35b156` | 200 | 62/62 | 4000 | 200, fallback | `096f865` |
| `Lee2019_MI__eegpt-pretrained@219dd7b2d1e2.npz` | `885bb2b2fab76216e56fb6d5d1942828d0eb024a97b28e2a00fe96321b6b68d2` | 2048 | 48/62 | 4000 | 256, config (not recorded) | `781de88` |
| `Lee2019_MI__labram-pretrained@c644177b77f7.npz` | `038470047f8a65d76c4ca258bb5d677003b09ca2a129f9c1f61cec46432fed3c` | 200 | 62/62 | 4000 | 200, fallback | `9adccd7` |
| `Lee2019_MI__STEEGFormer-base@150c4156e07b.npz` | `bcfcd3d68e98e12e49f235cf986e3d825f09c4cbb0329cfb7f958483b2e06a6b` | 768 | 60/62 | 4000 | 128, fallback | `096f865` |
| `Lee2019_MI__signal-jepa@d7ce10fd888f.npz` | `b91d21dcc1f60324599a3810c8f996e758ef68453d9145dceae2fbdce874cc06` | 64 | 62/62 | 4000 | 128, config (not recorded) | `781de88` |
| `ds004504__mirepnet-pretrained@34af751b8acb.skipped.json` | `79a9f7f877f975b52debaecfea8b28f357cefcabd992f7dc02addca3d4d1a4d6` | (none) | 30 of 45 template channels missing | (none) | (none) | `781de88` |
| `BNCI2014_001__mirepnet-pretrained@34af751b8acb.skipped.json` | `3f21c384a36a220393eb0a86c7d82cc5c59a097317576ff3a26afbb49747252d` | (none) | 24 of 45 template channels missing | (none) | (none) | `781de88` |
| `Lee2019_MI__mirepnet-pretrained@34af751b8acb.skipped.json` | `f83fd15127edd1f11aec8607d32333f6536b1094d403648cf70c7ca6922ab3f7` | (none) | 9 of 45 template channels missing | (none) | (none) | `781de88` |

**How to re-check:**
- Run `shasum -a 256 ~/data/nullcheck-fm/embeddings/*.npz ~/data/nullcheck-fm/embeddings/*.skipped.json` and
  compare with the table.
- The census `plan.json` copies these 18 hashes. Any other byte stops it.
- The ds004504 eegpt and signal-jepa files carry the four IFCN renames. No other file has a rename.
- "config (not recorded)" means the file predates the `sfreq_source` field (D5). Its `config_sfreq` (256 or 128)
  equals the rate used.

---

## 4. Deviation log since the plan (§3, §5.2 and owner decisions Q13–Q16)

| # | Change | Commit | Evidence | Files affected | Effect on the census |
|---|---|---|---|---|---|
| D1 | STEEGFormer-base `expected_sfreq` changed from null to **128 Hz** | `096f865` | The pinned card (SHA-256 above) says "Preprocessing: notch, 0.1-64 Hz band-pass, 128 Hz, per-channel z-score (E.3)". braindecode 2.1.0 states no rate. The paper and GitHub were not fetched (CLAUDE.md §9) | 3 STEEGFormer npz | Input is resampled 250 → 128 Hz |
| D2 | `config.json` without `sfreq` (missing or null) falls back to `models.yaml` `expected_sfreq`; provenance records `sfreq_source` (`config_json` / `models_yaml_fallback`) on the resample step | `096f865` | The first Colab batch exited 2 for CBraMod, LaBraM and STEEGFormer (no `sfreq`). A declared rate must still equal `expected_sfreq` | 9 npz (CBraMod, LaBraM, STEEGFormer; `config_sfreq` null) | Rates come from `models.yaml` evidence, not from `config.json` |
| D3 | LaBraM `init_kwargs: {use_mean_pooling: false}` | `9adccd7` | braindecode 2.1.0's default `True` drops the checkpoint's trained final `norm` and adds an untrained `fc_norm`, which the extractor refused (exit 2). With `False` all parameters outside the head are from the checkpoint. `return_features` still mean-pools the patch tokens (CLS excluded), so the readout in §1.2 is unchanged | 3 LaBraM npz | None on the readout rule; LaBraM rows exist |
| D4 | MIRepNet SKIPPED on **all three** datasets (`SKIPPED (channel map)`, no interpolation, Q15) | n/a (Q15) | Template channels missing: 30/45 (D-A), 24/45 (D-B), 9/45 (D-C) | 3 `.skipped.json` | MIRepNet has P7 only. D-C has one P7-RED FM with metrics (signal-jepa) instead of the two §5.2 expected |
| D5 | Three extractor versions across the 15 files (provenance only) | `781de88` / `096f865` / `9adccd7` | Each later version differs only by D1–D3, which do not apply to the earlier files' models. EEGPT and Signal-JEPA take the unchanged `config_json` path. `verify()` reads neither the extractor hash nor `sfreq_source` | 6 / 6 / 3 npz | None on the embeddings; the census records each file's own extractor hashes |

Deviations from §3 already logged in §3.8 (one readout for all models, the stricter digest check, the export format,
ESFR inputs and CIs) are not repeated here.

**Reading caveats (facts, not deviations):**
- **Channel coverage differs by model** (vocabulary mode, never interpolated): EEGPT uses 48/62 channels on D-C,
  STEEGFormer 60/62 on D-C, Signal-JEPA 21/22 on D-B. Classical rows use every container channel.
- **Input scale:** for five models the µV scale is assumed, not documented (Q13). STEEGFormer's card describes
  per-channel z-scoring in pretraining, which is not applied (Q14).
- **GPU determinism:** all 15 files come from one GPU type (Tesla T4). Bit-identity across devices is not claimed.

---

## 5. Exploratory hypotheses (non-directional; no confirmatory claim)

All four are **exploratory**:
- each states only that a quantity *differs*, never which way;
- none defines a new verdict over the matrix (§5.3);
- none is tested with a p-value;
- each is reported with the locked per-cell estimates and CIs only.

The cell sets are fixed now and are not edited after any score is seen.

| Id | Statement | Quantity | Cells compared (fixed now) |
|---|---|---|---|
| **FH1** | `shortcut_tax_pp` differs between P7-RED and P7-GREEN FMs on the same dataset | P2 `gap_pp` [`gap_ci_pp`] | **D-B:** STEEGFormer (RED) vs CBraMod, EEGPT, Signal-JEPA (GREEN). **D-C:** Signal-JEPA (RED) vs CBraMod, EEGPT (GREEN). **D-A:** not evaluable (no P7-RED FM). AMBER cells (LaBraM; STEEGFormer on D-A and D-C) are in neither group |
| **FH2** | `shortcut_tax_pp` of an FM differs from the classical decoders on the same dataset | P2 `gap_pp` [`gap_ci_pp`] | Each of the 5 FMs vs `ts-lr` and vs `psd-lr`, on each of D-A, D-B, D-C (30 pairs) |
| **FH3** | Within one FM, `shortcut_tax_pp` differs between its P7-RED dataset and its non-RED datasets | P2 `gap_pp` [`gap_ci_pp`] | STEEGFormer: D-B vs D-A and D-C. Signal-JEPA: D-C vs D-A and D-B. Datasets also differ in claim, paradigm and size, so this comparison is confounded by design and is descriptive only |
| **FH4** | FM embeddings carry a different amount of subject identity than log-PSD features (ESFR ≠ 1) | ESFR [paired subject-bootstrap CI] | Each of the 5 FMs on D-A (task reports) and on D-B and D-C (pooled P3-only diagnostic, Q6, reported in a separate column and never merged with D-A) |

**Reporting rule for every FH (owner decision S2 = (a), values only, 2026-12-20):**
- report each cell's point estimate and its own locked CI side by side, with the difference of point estimates;
- no label, threshold, CI-overlap or CI-excludes-1 statement, and no significance wording;
- an FH with any N/A or SKIPPED cell reports that cell as N/A with its reason; nothing is imputed.

---

## 6. Decision and reporting rules for the comparison matrix (§5.3–§5.5)

1. **Frozen scope.** `plan.json` holds:
   - the 24 rows (21 audited units + 3 MIRepNet P7-only rows) and the 12 pooled identity runs (10 FM + 2 `psd-lr`
     reference; §1.3);
   - the 18 file hashes of §3;
   - the `models.yaml`, `locked.yaml`, `LOCK.sha256` and fixture SHA-256s;
   - this packet's SHA-256 as signed, copied from the signing commit message and `docs/RUNLOG.md` (§8).

   After any score is seen, nothing is added, dropped, re-extracted or re-run with other settings. A change needs a
   signed amendment to this packet before the census resumes.
2. **Verification first.** `verify()` runs before every FM unit. NC-E016 stops the census; it is never skipped or
   caught.
3. **SKIPPED and N/A.**
   - MIRepNet rows show `SKIPPED (channel map)`, the missing-channel reason and the P7 state, with no metrics.
   - D-A P5 is SKIPPED for all estimators.
   - Locked N/A states (e.g. near-chance guards) are shown as words with their reason.
   - No cell is dropped from `census.json`, `census.md` or `census.svg`.
4. **Locked numbers only.** Every matrix value is copied from a unit's `nullcheck-report.json`, or from `esfr()`
   over two of them. Aggregation is a pure function of completed unit JSONs (§5.5). There is no new verdict, threshold
   or multiplicity-corrected test (§5.3, Q7).
5. **P7 display.** P7 is written as a word next to every FM label, never by colour alone (§5.4). The locked P1–P6
   `summary_state` is unchanged by P7 (Q5).
6. **Classical consistency check (owner decision S1 = keep, 2026-12-20).** Each census `ts-lr` and `psd-lr` unit
   report is compared field by field with `results/demo/<dataset>/<estimator>/nullcheck-report.json`. v1.0 wrote
   these with `json.dumps` (`report/json.py`), so floats are stored at full float64 precision, unrounded.
   - **Not compared** (recorded side by side in `census.json`): `created`; every `runtime_s`; `estimator` (repr);
     `oracle.n_jobs`, `oracle.python`, `oracle.version`; `provenance.mne_version`, `provenance.moabb_version`,
     `provenance.mne_bids_version` (ds004504 only); `provenance.root` (an absolute data path, ds004504 only). This list
     is exhaustive: it was checked against the full key tree (417 leaf paths) of all six v1.0 reports on 2026-12-20.
     The `source_sha256` keys are data-relative, and `provenance.manifest`, `processing` and `constructor` are fixed
     method strings, so all of them stay exact.
   - **Exact:**
     - key sets and list lengths;
     - every `verdict.state` and `summary_state`;
     - every int, bool and null;
     - every hash string;
     - `oracle.locked_config_sha256`, `seed`, `n_perm_*` and `bootstrap_b`.
   - **Floats:** `|census − v1.0| ≤ 1e-6` (absolute) on every raw serialized value. Probabilities and accuracies are
     in [0, 1]; percentage points are in pp.
   - **Strings with printed numbers** (`verdict.reason`, `notes`, `deviations`, `not_scored`):
     - the text must match exactly once every decimal number is masked;
     - each masked number may differ by at most one unit in its last printed digit. The locked verdicts print
       `.1f`/`.3f`/`.4f` roundings of raw fields that the float rule already checks.
   - **On any failure:** the census stops and the first differing path goes to `BLOCKED.md` as a presumed bug. No
     tolerance is widened after a failure.
7. **Surprising cells (CLAUDE.md §6).**
   - **Trigger:** an FM row whose overall verdict colour, the locked P1–P6 `summary_state`, differs from **both**
     classical rows (`ts-lr` and `psd-lr`) on the same dataset.
   - **What follows is descriptive only:**
     - the cell is written to `BLOCKED.md` with a hygiene audit (fit indices, split, `verify()` record, per-probe
       states) before it is cited;
     - the census does not stop for it, and the cell stays in every output;
     - no rule, threshold, verdict, cell set or hypothesis changes.
   - **If the audit finds a NullCheck bug:** the census stops and an owner ticket is opened. Nothing is fixed in
     place.
   - **Already known:** D-B has `summary_state` RED in every row, from P1 alone (§7), so the trigger cannot fire on
     D-B. It applies to D-A and D-C.
8. **Naming.** Census output names model repos, never papers (§5.6).
9. **Execution.** Execution follows §5.5: lock file, dataset-major order, atomic unit writes, `n_jobs=1` on this
   8 GiB machine (Q10), and P7 live once per card.

---

## 7. Information already known before this packet (not blind)

- **Classical reports exist.** The v1.0 `ts-lr` and `psd-lr` reports for D-A, D-B and D-C are in `results/demo/`
  and are cited in the README and technical note. Classical rows, and so the classical side of FH2, are not blind.
  Only the FM cells are.
- **`lee2019_mi/psd-lr` P5 is SKIPPED** (non-positive PSD value; `BLOCKED.md` open item 1, undiagnosed). This is
  locked behaviour and stays as is.
- **D-B structural P1 RED.** P1 uses no estimator: the naive split shares sessions under a cross-session claim. The
  locked `summary()` takes the worst scored state, so every D-B row, FM rows included, has `summary_state` RED.
  Only the other probe states on D-B are unknown.

---

## 8. Owner sign-off

Tick each item, then sign.

| # | Item | Approved |
|---|---|---|
| 1 | Roster, pinned revisions and README SHA-256s (§1.1) | [x] |
| 2 | Readout, pooling and preprocessing as fixed by `models.yaml` `567c38c2…` (§1.2) | [x] |
| 3 | Estimators, locked oracle (gate 2) and unit list: 21 units + 3 MIRepNet P7-only rows + 12 pooled identity runs (10 FM + 2 `psd-lr` reference) (§1.3) | [x] |
| 4 | Tier-1 datasets, expected P7 states, D-A P5 unsupported (§2) | [x] |
| 5 | Manifest of 15 npz + 3 `.skipped.json` (§3), as pinned by the manifest SHA-256 below | [x] |
| 6 | Deviations D1–D5 and reading caveats (§4) | [x] |
| 7 | Hypotheses FH1–FH4, their fixed cell sets and the values-only reporting rule (§5) | [x] |
| 8 | Decision and reporting rules 1–9 (§6) | [x] |
| 9 | Known, non-blind information (§7) | [x] |

**Owner decisions already given (in session, 2026-12-20):**
- **S1:** rule 6 kept, with the explicit comparison in §6.6 (exact states and ints; floats within 1e-6 absolute;
  printed numbers within one unit of their last digit).
- **S2:** (a) values only.
- **FH1:** accepted with one P7-RED FM on D-C; AMBER cells excluded from both groups.
- **§7:** non-blind classical rows accepted.
- **Rule 7:** keep, with a descriptive follow-up only.
- **Pooled ESFR runs:** 10 FM + 2 `psd-lr` reference.

**Pinned input:** `docs/V2_PREREG_MANIFEST.json`, SHA-256
`241bc44fa47824aabbbbfafb9a570d864ac20667bc0ed5cfc68acba32dc44e40`.

**Where this packet's own hash goes:** a file cannot contain its own hash. The SHA-256 of the signed
`docs/V2_PREREG_PACKET.md` is recorded in the signing commit message and in `docs/RUNLOG.md`, and the census
`plan.json` copies it from there.

Owner: Varun Bajpai

Signature: Varun Bajpai

Date: 2026-12-20

Notes or amendments: None
