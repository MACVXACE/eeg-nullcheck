---
license: cc-by-nc-4.0
library_name: braindecode
tags:
- braindecode
- pytorch
- safetensors
- eeg
- neurorvq
datasets:
- BCIC-IV-1
- WAY-EEG-GAL
- on004362
- nm000216
- Inria-BCI-Challenge
- Trujillo2020
- Trujillo2017
- SPIS-Resting-State
- TUAR
- nm000385
- TUEP
- TUSZ
---

# neurorvq-eeg-pretrained

Weights of the NeuroRVQ-EEG foundation model encoder for
[`braindecode.models.NeuroRVQ`](https://braindecode.org/stable/generated/braindecode.models.NeuroRVQ.html)
(`modality="eeg"`), converted from the authors' release. The classification head is not pretrained (it is not in the weight files and is randomly initialised at load); fine-tune or linear-probe before use.

```python
from braindecode.models import NeuroRVQ
model = NeuroRVQ.from_pretrained("braindecode/neurorvq-eeg-pretrained", chs_info=raw.info["chs"], n_outputs=2)
```

Channel names must come from the model's EEG channel list (see the class docstring). The
channels and window in `config.json` (19 EEG channels (10-20), 800 samples at 200 Hz) are only a default; pass `chs_info` (or
`channel_names` and `n_chans`) and `n_times`. Input is expected at that sampling rate,
preprocessed as in the authors' examples; the model does not preprocess.

## Source and conversion

- Source: [ntinosbarmpas/NeuroRVQ](https://huggingface.co/ntinosbarmpas/NeuroRVQ) at revision
  `d944b87f44ae0ba2923b2f10d0518f23f6803b76`, file `pretrained_models/foundation_models/NeuroRVQ_EEG_foundation_model_v1.pt` (sha256 `d14ef4eae2d4594d5f1f709226a3bb5f362afd84b68050d5da0fa0586aea886a`), CC BY-NC 4.0.
  Code: [KonstantinosBarmpas/NeuroRVQ](https://github.com/KonstantinosBarmpas/NeuroRVQ).
- `convert_neurorvq_checkpoint.py` (in this repository) renames the Transformer
  feed-forward `mlp.fc1`/`mlp.fc2` keys to braindecode's `mlp.0`/`mlp.2`, drops the
  pretraining-only tensors (`mask_token`, `norm_pre`, `head_pre_*`) and writes
  `config.json`, `model.safetensors` and `pytorch_model.bin` with `save_pretrained`.
- The converted model's outputs equal the authors' module loading the original file
  (max-abs difference 0.0 on random inputs).
- Requires a braindecode version newer than 1.8.1.

<!-- braindecode:training-data -->
## Training data

The data that shaped these weights. The ids are the `datasets:` field of this card,
which braindecode reads into `model.card_data.datasets` when you call
`from_pretrained` (MOABB class names for MOABB datasets, OpenNeuro / NEMAR
accessions, Hub ids otherwise). `nm`/`on` ids are datasets on [NEMAR](https://nemar.org)
(`on` = NEMAR's copy of the OpenNeuro dataset with the same number). Rows marked
`private:` are data the authors did not release; they are not in `datasets:`.

| `datasets:` id | Dataset | Stage | Modality |
|---|---|---|---|
| `BCIC-IV-1` | [BCI Competition IV dataset 1 (Blankertz et al. 2007; motor imagery; listed with 64 ch in the NeuroRVQ table)](https://www.bbci.de/competition/iv/desc_1.html) | pretraining | EEG |
| `WAY-EEG-GAL` | [Grasp-and-Lift EEG (WAY-EEG-GAL; Luciw et al. 2014; 32 ch)](https://www.kaggle.com/c/grasp-and-lift-eeg-detection) | pretraining | EEG |
| [`on004362`](https://nemar.org/dataset/on004362) | [EEG Motor Movement/Imagery Dataset (EEGMMIDB, Schalk et al. 2004); MOABB PhysionetMI](https://physionet.org/content/eegmmidb/1.0.0/) | pretraining | EEG |
| [`nm000216`](https://nemar.org/dataset/nm000216) | [Brain Invaders calibration-less P300 BCI, flash-duration modulation (bi2015a; Korczowski et al. 2019); MOABB BI2015a](https://zenodo.org/record/3266930) | pretraining | EEG |
| `Inria-BCI-Challenge` | [Inria BCI Challenge / Kaggle ERN (Margaux et al. 2012; P300-speller error-related potentials, 56 ch)](https://www.kaggle.com/c/inria-bci-challenge) | pretraining | EEG |
| `Trujillo2020` | [Raw EEG Data (Trujillo 2020; information-integration and rule-based categorization, 64 ch), Texas Data Repository](https://doi.org/10.18738/T8/SS2NHB) | pretraining | EEG |
| `Trujillo2017` | [Resting-state EEG (Trujillo et al. 2017, Front. Neurosci.; 64 ch)](https://doi.org/10.3389/fnins.2017.00425) | pretraining | EEG |
| `SPIS-Resting-State` | [SPIS Resting State Dataset (Torkamani-Azar et al.; 64 ch)](https://github.com/mastaneht/SPIS-Resting-State-Dataset) | pretraining | EEG |
| `TUAR` | [TUH EEG Artifact Corpus](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/) | pretraining | EEG |
| [`nm000385`](https://nemar.org/dataset/nm000385) | [Siena Scalp EEG Database (Detti et al. 2020)](https://physionet.org/content/siena-scalp-eeg/1.0.0/) | pretraining | EEG |
| `TUEP` | [TUH EEG Epilepsy Corpus](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/) | pretraining | EEG |
| `TUSZ` | [TUH EEG Seizure Corpus](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/) | pretraining | EEG |
| `private:NeuroRVQ-self-collected-motor-EEG` | [Proprietary ~235 h motor-imagery/movement EEG, 29 channels, collected by the authors (Imperial College London / Cogitat)](https://arxiv.org/abs/2510.13068) | pretraining | EEG |

- NeuroRVQ-FM masked-token prediction (symmetric masking) on the Appendix E EEG datasets, targets = codes of the EEG NeuroRVQ tokenizer (trained on the same datasets). No downstream fine-tuning in these weights (no classification head).
- Sources: arXiv:2510.13068v4 (2026-05-17; NeurIPS 2026 version), HTML text src/arxiv_v4_html.txt, Appendix E 'Datasets'; https://huggingface.co/ntinosbarmpas/NeuroRVQ/commits/d944b87f44ae0ba2923b2f10d0518f23f6803b76 (old history): both EEG files added in commit 27f9443670 'Upload 25 files' 2025-11-30T00:30:30Z, unchanged in every later ...; OpenReview ICLR 2026 Submission18900 (forum m38Hle9Utx, 'Rejected_Submission'), author comment ZOpRf1Gp0I, text via https://api2.openreview.net/notes/search?term=NeuroRVQ (scratch/iclr2026_forum_notes.txt).


## Citation

```bibtex
@misc{neurorvq,
  title         = {NeuroRVQ: Multi-Scale Biosignal Tokenization for Generative Foundation Models},
  author        = {Konstantinos Barmpas and Na Lee and Dimitrios Chalatsis and William Raftery and
                   Yannis Panagakis and Dimitrios A. Adamos and Nikolaos Laskaris and
                   Alexandros Koliousis and Dario Farina and Stefanos Zafeiriou},
  year          = {2026},
  eprint        = {2510.13068},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2510.13068},
}

@article{aristimunha2025braindecode,
  title   = {Braindecode: a deep learning library for raw electrophysiological data},
  author  = {Aristimunha, Bruno and others},
  journal = {Zenodo},
  year    = {2025},
  doi     = {10.5281/zenodo.17699192},
}
```

## License

CC BY-NC 4.0 (Attribution-NonCommercial), as the original NeuroRVQ release: non-commercial
use only, with attribution to Barmpas et al. and the source repository above.
