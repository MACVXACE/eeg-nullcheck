---
library_name: braindecode
license: bsd-3-clause
pipeline_tag: feature-extraction
tags:
- eeg
- pytorch
- electroencephalography
- foundation-model
- braindecode
- self-supervised-learning
- masked-autoencoder
- gaudi-hpu
datasets:
- tuab
model-index:
- name: EEGX-v2-d8w64-TUAB
  results:
  - task:
      type: eeg-classification
      name: Pathology Detection (TUAB)
    dataset:
      name: TUH Abnormal EEG Corpus (TUAB eval)
      type: tuab
    metrics:
    - name: Recording Balanced Accuracy
      type: balanced_accuracy
      value: 0.7887
    - name: Recording AUROC
      type: auroc
      value: 0.8616
    - name: Recording Accuracy
      type: accuracy
      value: 0.7947
    - name: Window Balanced Accuracy
      type: balanced_accuracy
      value: 0.7389
    - name: Window AUROC
      type: auroc
      value: 0.8071
  - task:
      type: eeg-classification
      name: P300 ERP Detection (NeuralBench)
    dataset:
      name: NeuralBench EEG P3
      type: neuralbench-p3
    metrics:
    - name: Balanced Accuracy
      type: balanced_accuracy
      value: 0.5997
    - name: AUROC
      type: auroc
      value: 0.6640
---

# EEG-X v2 (`d8w64`) — Open Pretrained Weights for Braindecode

Openly pretrained **`braindecode.models.EEGX`** (`eegx_hybrid_v2`, default `d8w64`) encoder weights trained from scratch on the **TUH Abnormal EEG Corpus (TUAB)** training split using 8× Intel Gaudi2 HPUs.

Unlike Emotiv's upstream research-only checkpoints, these weights were **independently trained from scratch** and are released under the **BSD-3-Clause** license for unrestricted academic, open-source, and commercial use with [Braindecode](https://braindecode.org).

- **Model class:** `braindecode.models.EEGX` (`eegx_hybrid_v2`, `d8w64`)
- **Parameters:** `402,258` encoder parameters (`1.7 MB` `model.safetensors`)
- **Weights SHA-256:** `d16c74377f2830b7b4080096a55c61e932148a8f2e83dcaab2c998ee613186f6`
- **Reference paper:** Mohammadi Foumani et al., *EEG-X: Toward Device-Agnostic and Noise-Robust Foundation Models for EEG* ([arXiv:2511.08861](https://arxiv.org/abs/2511.08861))
- **License:** BSD-3-Clause

---

## Architecture & Input Specification

| Component | Specification |
|---|---|
| **Architecture** | `eegx_hybrid_v2` (`d8w64`): hybrid raw + Hann-windowed orthonormal rFFT tokenizer, 8-layer post-RMSNorm transformer with Q/K-RMSNorm & learned residual scalars |
| **Dimensions** | `embed_dim=64`, `n_layers=8`, `n_heads=8`, `hidden_dim=256`, `patch_size=32`, `drop_prob=0.1` |
| **Sampling rate** | `128 Hz` (`patch_size=32` = `0.25 s` per patch) |
| **Filtering** | `0.5–45.0 Hz` zero-phase Hamming FIR bandpass (`firwin`) |
| **Normalization** | Per-recording, per-channel z-score clipped to `[-15, 15]` (no per-window normalization) |
| **Pretraining montage** | 19 TUH channels in `colin27_1005` order: `Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fz Cz Pz` |
| **Spatial encoding** | 3D unit-sphere-normalized coordinates from MNE's `colin27_1005` (343 sites) with log-spaced sin/cos frequencies |

---

## Quick Start

### 1. Feature Extraction

```python
import torch
from braindecode.models import EEGX

model = EEGX.from_pretrained("braindecode/EEGX").eval()

# 19 TUH channels, 10 s window at 128 Hz (0.5-45 Hz filtered, per-recording z-scored, clipped to [-15, 15])
x = torch.randn(2, 19, 1280)
with torch.inference_mode():
    out = model(x, return_features=True)
    tokens = out["features"]      # (2, 760, 64)  -> 40 patches x 19 channels
    embedding = out["embedding"]  # (2, 64)       -> mean-pooled representation
```

### 2. Fine-Tuning on a Downstream Classification Task

```python
from braindecode.models import EEGX

model = EEGX.from_pretrained("braindecode/EEGX")
model.reset_head(n_outputs=4)  # attach a fresh 4-class classification head
logits = model(x)              # (2, 4)
```

### 3. Arbitrary 10-05 Montages

The spatial encoding bank covers all 343 electrodes in MNE's `colin27_1005` montage (including legacy `T3/T4/T5/T6` aliases). For downstream datasets with different channel subsets or orders, align channels to `colin27_1005` via `chs_info` or a montage adapter (e.g., `BrainDecodeAdapter` in NeuralBench).

---

## Pretraining Procedure

Full self-contained training code, configuration, and per-epoch logs are included in [`train/`](./train):
- [`train/eegx_pretrain.py`](./train/eegx_pretrain.py) — PyTorch Lightning + Gaudi HPU pretraining script
- [`train/eegx_v2_tuab_hpu.yaml`](./train/eegx_v2_tuab_hpu.yaml) — exact hyperparameter configuration
- [`train/history.csv`](./train/history.csv) — all 100 epochs of train/val metrics

### Dataset & Split Hygiene
- **Corpus:** TUH Abnormal EEG Corpus (`TUAB`) **`train` split only** (2,717 recordings across 2,076 unique subjects; ~930 hours of clinical EEG).
- **Zero-leakage split:** Subject-level 90/10 split of `TUAB/train` -> **335,863 train windows** (1,868 subjects) and **36,647 validation windows** (208 subjects). The official **`TUAB/eval` split (276 recordings) was strictly held out** and never seen during pretraining.
- **Channel alignment:** Legacy `EEG *-REF` prefixes/suffixes and `T3/T4/T5/T6` names were normalized to `T7/T8/P7/P8` and explicitly ordered with `raw.pick(picks).reorder_channels(picks)`.

### Objective & Optimization
- **Objective:** Asymmetric masked autoencoder (75% random token masking, visible-only `EEGX` encoder, 1-layer cross-attention predictor, 4-layer decoder) minimizing $\mathcal{L} = \mathcal{L}_{\mathrm{raw\_mse}} + \mathcal{L}_{\mathrm{SoftDiCT}}$ with unit weight `1.0` (`kernels=(9, 15)`, `dilations=(1, 2, 4, 8, 16)`, `G=8` groups, `K=32` zero-mean unit-L2 kernels per group, $\tau = 1.0$).
- **Optimizer:** `StableAdamW` (`lr=2.4e-4`, `betas=(0.9, 0.95)`, `eps=1e-9`, `weight_decay=0.01`), 10-epoch linear warmup + cosine decay to `1e-5`, gradient clipping `5.0`, global batch size `256` (`32 × 8` Gaudi2 HPUs), `bf16-mixed` (`PT_HPU_LAZY_MODE=1`), 100 epochs (`12h 22m`, zero NaNs).

### Pretraining Curves

| Epoch | `train_raw` | `train_dict` | `val_raw` | `val_dict` |
|---:|---:|---:|---:|---:|
| 0 | 0.94339 | 6.29e-4 | 0.86089 | 5.57e-4 |
| 10 | 0.80486 | 5.70e-4 | 0.78839 | 5.59e-4 |
| 30 | 0.71416 | 5.39e-4 | 0.69341 | 5.21e-4 |
| 57 | 0.61484 | 4.90e-4 | 0.58638 | 4.66e-4 |
| 81 | 0.58135 | 4.65e-4 | 0.54680 | 4.41e-4 |
| **97 (best, exported)** | **0.57634** | **4.60e-4** | **0.54074** | **4.40e-4** |
| 99 | 0.57615 | 4.60e-4 | 0.54128 | 4.40e-4 |

Reproduce pretraining on 8× Gaudi2 HPUs:
```bash
PT_HPU_LAZY_MODE=1 torchrun --standalone --nproc_per_node=8 \
  train/eegx_pretrain.py --config train/eegx_v2_tuab_hpu.yaml
```

---

## Downstream Evaluation (NeuralBench)

Evaluated on Intel Gaudi2 HPU with [NeuralBench](https://github.com/facebookresearch/neuroai) using the default LP-FT attentive probe protocol (`unfreeze_at_epoch=3`, `TwoPhaseCosine`, `bf16-mixed`, 3 seeds: `33, 34, 35`):

| Task | Seeds | `test/acc` | `test/bal_acc` | `test/auroc` | `test/auprc` | Recording `test/full/bal_acc` | Recording `test/full/auroc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`pathology`** (TUAB `eval`) | 3 | `0.7442 ± 0.0011` | `0.7389 ± 0.0033` | `0.8071 ± 0.0025` | `0.8049 ± 0.0021` | **`0.7887 ± 0.0054`** | **`0.8616 ± 0.0031`** |
| **`p3`** (`lite`) | 3 | `0.5196 ± 0.0064` | `0.5997 ± 0.0015` | `0.6640 ± 0.0037` | `0.6107 ± 0.0015` | — | — |
| **`typing`** (`lite`) | 3 | `0.0840 ± 0.0083` | `0.0408 ± 0.0015` | `0.5242 ± 0.0051` | `0.0377 ± 0.0004` | — | — |

Per-seed `pathology` (`TUAB eval`) breakdown:
- **Seed 33:** `full/bal_acc = 0.7813`, `full/auroc = 0.8585`, `full/acc = 0.7899`
- **Seed 34:** `full/bal_acc = 0.7938`, `full/auroc = 0.8603`, `full/acc = 0.8007`
- **Seed 35:** `full/bal_acc = 0.7910`, `full/auroc = 0.8658`, `full/acc = 0.7935`

> **Scaling note:** This checkpoint was pretrained exclusively on `TUAB/train` (~930 h, 402K params). Upstream EEG-X models pretrained on full TUEG + multi-corpus data (~10× more pretraining hours) typically score ~3 pp higher on TUAB (`~0.81–0.83` balanced accuracy / `~0.88–0.90` AUROC).

---

## Limitations & Intended Use

- **Research & benchmarking only:** Although released under BSD-3-Clause, this model is **not** a medical device and must not be used for clinical diagnosis or patient care.
- **Domain shift:** Pretraining used 19-channel clinical scalp EEG (`TUAB`, 128 Hz, 0.5–45 Hz). Performance on high-density consumer/research caps, different sampling rates, or non-clinical paradigms (e.g., motor imagery, typing) benefits from downstream fine-tuning.
- **Legacy v1 scripts:** `convert_eegx.py` and `verify_eegx.py` remain in this repository for historical reference with Emotiv's older 4-layer EEG-X v1 checkpoints (`be72d069`, governed by Emotiv's research-and-academic-use terms); they are not used for the v2 `model.safetensors` weights above.

---

## Citation

If you use these weights or the EEG-X architecture, please cite both the EEG-X paper and Braindecode:

```bibtex
@article{mohammadifoumani2025eegx,
  title   = {EEG-X: Toward Device-Agnostic and Noise-Robust Foundation Models for EEG},
  author  = {Mohammadi Foumani, Navid and Ghane, Soheila and Nguyen, Nam and Salehi, Mahsa and Webb, Geoffrey I. and Mackellar, Geoffrey},
  journal = {arXiv preprint arXiv:2511.08861},
  year    = {2025}
}

@article{schirrmeister2017deep,
  title   = {Deep learning with convolutional neural networks for EEG decoding and visualization},
  author  = {Schirrmeister, Robin Tibor and Springenberg, Jost Tobias and Fiederer, Lukas Dominique Josef and Glasstetter, Martin and Eggensperger, Katharina and Tangermann, Michael and Hutter, Frank and Burgard, Wolfram and Ball, Tonio},
  journal = {Human Brain Mapping},
  volume  = {38},
  number  = {11},
  pages   = {5391--5420},
  year    = {2017}
}
```
