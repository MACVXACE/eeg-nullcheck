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
- **Preprocessing (epoch-local):**
  1. channel selection by name;
  2. volts to the model's input unit;
  3. `resample_poly(padtype="line")` to the rate in the pinned `config.json`;
  4. float32.
- **Not applied:** band-pass, normalisation or alignment (Q14).
- **No scores:** extraction computes none. Scores come only from audits run after the V2 pre-registration
  sign-off (plan §5.6).

## 7. Open owner questions (models.yaml stays `owner_status: provisional` until answered)

| Q | Question | Current setting |
|---|---|---|
| Q13 | Input unit for models whose unit is stated neither by braindecode 2.1.0 nor by the pinned card (CBraMod, EEGPT, LaBraM, STEEGFormer, MIRepNet). Only Signal-JEPA documents µV. Original repositories are outside the §9 network allowlist, so their conventions were not checked | µV for all six |
| Q14 | Pretraining preprocessing beyond resampling. Signal-JEPA's docs ask for its 0.5–40 Hz band-pass. MIRepNet's paper uses 8–30 Hz and Euclidean alignment, which is not epoch-local: it uses every trial of a session, test trials included | none applied |
| Q15 | Channels are never interpolated. MIRepNet's 45-channel template is not contained in any Tier-1 montage, so all three of its cells, including the D-C cell that P7 rates RED, are `SKIPPED (channel map)` | no interpolation |
| Q16 | D-A uses the old 10-20 names T3/T4/T5/T6. No synonym map is applied, so models whose vocabulary has only T7/T8/P7/P8 drop those four channels | no renaming |
