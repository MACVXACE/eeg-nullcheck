# Frozen foundation-model embeddings: how to extract them (NC-V2-001, Module B)

The owner runs this by hand on a free Colab or Kaggle GPU (owner Q1). Nothing here widens CLAUDE.md §9: the
audit machine never downloads weights, and the audit `.venv` never gets torch or braindecode.

## 1. What runs where

| Step | Where | Command | Output |
|---|---|---|---|
| 1. Export | audit Mac (`.venv`) | `scripts/export_fm_container.py` | `~/data/nullcheck-fm/<dataset>/`: `eeg.npy`, per-epoch SHA-256, valid P5 windows, `export.json`. No labels, no subject ids |
| 2. Extract | GPU host (pinned env) | `scripts/extract_fm_embeddings.py` | `<dataset_id>__<model>@<sha12>.npz` + `.npz.sha256`, or `.skipped.json` (exit code 3) |
| 3. Audit | audit Mac (`.venv`) | `eeg_nullcheck.fm.embeddings.audit_frozen` (census, Module C) | `verify()` first (NC-E016, uncaught), then locked P1–P6 via the v2 harness |

The extractor re-checks every export file's SHA-256 and every epoch's digest before the model runs. It also refuses
an environment that differs from `scripts/fm_extract_requirements.txt`, a README that differs from the P7-pinned
card, and any parameter outside the classification head that the checkpoint did not supply.

## 2. On the Mac (once per dataset; about 4 GB in total)

```bash
cd ~/eeg-nullcheck
.venv/bin/python scripts/export_fm_container.py --config configs/demo/ds004504.yaml     --out ~/data/nullcheck-fm
.venv/bin/python scripts/export_fm_container.py --config configs/demo/bnci2014_001.yaml --out ~/data/nullcheck-fm
.venv/bin/python scripts/export_fm_container.py --config configs/demo/lee2019_mi.yaml   --out ~/data/nullcheck-fm
# The three files the GPU host needs, at the committed revision (paths kept: the script finds models.yaml by them)
mkdir -p ~/data/nullcheck-fm/extractor && git archive --format=tar HEAD scripts/extract_fm_embeddings.py \
    scripts/fm_extract_requirements.txt src/eeg_nullcheck/fm/models.yaml | tar -x -C ~/data/nullcheck-fm/extractor
```

Upload the folder `~/data/nullcheck-fm` (the three export folders plus `extractor/`):
- **Colab:** to Google Drive as `MyDrive/nullcheck-fm`.
- **Kaggle:** as a private Kaggle Dataset named `nullcheck-fm`.

## 3. Colab (GPU runtime, T4)

Run each block as one cell:

```python
from google.colab import drive; drive.mount("/content/drive")
```

```bash
%%bash
set -e
python -V                                   # must print 3.12 or later
rm -rf /content/nc && cp -r /content/drive/MyDrive/nullcheck-fm/extractor /content/nc
pip install -q -r /content/nc/scripts/fm_extract_requirements.txt
```

If pip replaced numpy, scipy or torch, restart the runtime (Runtime → Restart session), then run the drive cell
again and continue:

```bash
%%bash
cd /content/nc
for d in ds004504 bnci2014_001 lee2019_mi; do
  cp -r /content/drive/MyDrive/nullcheck-fm/$d /content/$d
  for m in cbramod-pretrained eegpt-pretrained labram-pretrained STEEGFormer-base signal-jepa mirepnet-pretrained; do
    python scripts/extract_fm_embeddings.py --export /content/$d --model $m \
        --out /content/drive/MyDrive/nullcheck-fm/embeddings || echo "EXIT $? $d $m"
  done
  rm -rf /content/$d
done
ls -la /content/drive/MyDrive/nullcheck-fm/embeddings
```

## 4. Kaggle (GPU T4 x2 or P100; Internet on)

Add the `nullcheck-fm` dataset to the notebook, then run:

```bash
%%bash
set -e
python -V                                   # must print 3.12 or later
IN=/kaggle/input/nullcheck-fm             # adjust if Kaggle mounts the dataset elsewhere
rm -rf /kaggle/working/nc && cp -r $IN/extractor /kaggle/working/nc
pip install -q -r /kaggle/working/nc/scripts/fm_extract_requirements.txt
cd /kaggle/working/nc
for d in ds004504 bnci2014_001 lee2019_mi; do
  for m in cbramod-pretrained eegpt-pretrained labram-pretrained STEEGFormer-base signal-jepa mirepnet-pretrained; do
    python scripts/extract_fm_embeddings.py --export $IN/$d --model $m \
        --out /kaggle/working/embeddings || echo "EXIT $? $d $m"
  done
done
```

Download `/kaggle/working/embeddings` from the Output tab.

## 5. Exit codes and what to send back

- **Exit 0:** wrote the `.npz` and its `.sha256`.
- **Exit 3 (`SKIPPED (channel map)`):** wrote `.skipped.json`. The model needs channels the recording lacks, and they
  are never interpolated or zero-filled.
- **Exit 2:** provenance or environment refusal; nothing was written. The message names the check. Common cases:
  - a pin mismatch: fix the install;
  - `no kernels for this GPU`: the PyPI torch 2.16.0 wheel is built for CUDA 13; if it lacks the GPU's
    architecture, rerun with `--device cpu`.
- **Bring back:** copy the whole `embeddings/` folder to `~/data/nullcheck-fm/embeddings/` on the Mac. Keep every
  `.npz.sha256` next to its `.npz`, because `audit_frozen` reads it.

## 6. What is and is not claimed

- **Determinism:**
  - `model.eval()`, `torch.no_grad()`, `torch.use_deterministic_algorithms(True)` and
    `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
  - CPU runs are repeatable on one host. GPU results record the device and are not claimed bit-identical across
    devices.
  - Audits are deterministic given the `.npz`.
- **Embedding:** braindecode's own `model(x, return_features=True)["embedding"]` (mean over all non-feature axes),
  the same for every model, fixed in `src/eeg_nullcheck/fm/models.yaml` before any score exists.
- **LaBraM `use_mean_pooling: false`** (`init_kwargs`, recorded in the npz `model.init_kwargs`). braindecode 2.1.0's
  default (`True`) replaces the checkpoint's trained final per-token `norm` with an untrained `fc_norm`, so the
  extractor refuses it (exit 2, `fc_norm.weight`, `fc_norm.bias`). With `False` every parameter outside the head
  comes from the checkpoint. The `return_features` path still returns the patch tokens after that `norm`, and the
  embedding is their mean, with CLS excluded. The CLS readout that braindecode documents for `False` applies only to
  the classification forward, which is never called. Our 2 s epochs give 2 patches at 200 Hz, within the
  checkpoint's 16 time slots, so no time slot keeps its initialization.
- **Preprocessing (epoch-local):**
  1. channel selection by name. The only renaming is the owner-Q16 IFCN 1991 synonym map (T3→T7, T4→T8, T5→P7,
     T6→P8), used only when the model's vocabulary lacks the old name and has the new one. Every rename is logged
     in the npz provenance (`channels.renamed`), and `verify()` rejects any other rename (NC-E016);
  2. volts to µV for every model (Q13). `unit_source` records `card_documented` for Signal-JEPA and
     `assumed_uV_unverified` for the other five;
  3. `resample_poly(padtype="line")` to the rate in the pinned `config.json`. When `config.json` omits `sfreq` or
     sets it to `null` (CBraMod, LaBraM and STEEGFormer at their pinned revisions, per the owner's 2026-12-19
     Colab run, exit 2), the rate is `models.yaml`
     `expected_sfreq`: 200, 200 and 128 Hz, each with its `sfreq_evidence`. A declared rate must equal
     `expected_sfreq`. The npz provenance records `sfreq_source` (`config_json` or `models_yaml_fallback`) on the
     `resample_poly` step, next to the scale step's `unit_source`;
  4. float32.
- **Not applied (Q14):** no band-pass, normalisation or Euclidean alignment. Session-level alignment would use test
  trials.
- **Never interpolated (Q15):** MIRepNet's 45-channel template is not contained in any Tier-1 montage, so all three
  of its cells are `SKIPPED (channel map)` (exit 3). Its P7 verdicts stand in the census.
- **No scores:** extraction computes none. Scores come only from audits run after the V2 pre-registration
  sign-off (plan §5.6).

## 7. Owner decisions (2026-12-19; `models.yaml` `owner_status: approved`)

| Q | Decision |
|---|---|
| Q13 | µV for all six models. `unit_source: card_documented` for Signal-JEPA; `assumed_uV_unverified` for CBraMod, EEGPT, LaBraM, STEEGFormer and MIRepNet, whose unit neither braindecode 2.1.0 nor the pinned card states |
| Q14 | No extra pretraining preprocessing: no band-pass override, and no Euclidean alignment |
| Q15 | MIRepNet stays `SKIPPED (channel map)` with no interpolation; its P7 verdict (RED on D-C) still stands |
| Q16 | IFCN 1991 10-20 synonyms T3→T7, T4→T8, T5→P7, T6→P8 only, applied as in §6 and logged per file. No other renaming |
