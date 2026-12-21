---
library_name: braindecode
license: bsd-3-clause
tags:
- BIOT
- braindecode
- model_hub_mixin
- pytorch_model_hub_mixin
datasets:
- SHHS
- PREST
---

This model has been pushed to the Hub using the [PytorchModelHubMixin](https://huggingface.co/docs/huggingface_hub/package_reference/mixins#huggingface_hub.PyTorchModelHubMixin) integration:
- Code: https://braindecode.org
- Paper: [More Information Needed]
- Docs: https://braindecode.org/stable/generated/braindecode.models.BIOT.html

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
| `SHHS` | [Sleep Heart Health Study (EEG channels C3-A2, C4-A1 only, labels not used)](https://sleepdata.org/datasets/shhs) | pretraining | EEG |
| `PREST` | [PREST: private resting-EEG corpus (Massachusetts General Hospital EEG corpus per the BIOT README; 6,478 recordings, 16 bipolar montages, 200 Hz)](https://github.com/ycq091044/BIOT#2-eeg-pre-trained-models-all-re-sampled-to-200hz) | pretraining | EEG |

- joint unsupervised pretraining on ~5M PREST 10-s samples + ~5M SHHS 30-s sleep EEG samples (C3-A2, C4-A1; sleep labels not used)
- Sources: https://github.com/ycq091044/BIOT README, section 2; arXiv:2305.10351 p.8 (Sec. 3.4); tensor hash check: GitHub EEG-SHHS+PREST-18-channels.ckpt vs hosted model.safetensors.



## Pretrained components

The encoder comes from the authors’ SHHS+PREST checkpoint. Its classification head is newly initialized in the braindecode export and must be trained on the downstream task.


## Cite Braindecode

If you use this braindecode port in scientific work, cite the software on Zenodo,
[doi:10.5281/zenodo.17699192](https://doi.org/10.5281/zenodo.17699192),
and the original model and datasets cited above.

```bibtex
@software{braindecode,
  author = {Aristimunha, Bruno and
            Guetschel, Pierre and
            Wimpff, Martin and
            Gemein, Lukas and
            Rommel, Cedric and
            Banville, Hubert and
            Sliwowski, Maciej and
            Wilson, Daniel and
            Brandt, Simon and
            Gnassounou, Théo and
            Paillard, Joseph and
            {Junqueira Lopes}, Bruna and
            Sedlar, Sara and
            Moreau, Thomas and
            Chevallier, Sylvain and
            Gramfort, Alexandre and
            Schirrmeister, Robin Tibor},
  title = {Braindecode: toolbox for decoding raw electrophysiological brain data
           with deep learning models},
  url = {https://github.com/braindecode/braindecode},
  doi = {10.5281/zenodo.17699192},
  publisher = {Zenodo},
  license = {BSD-3-Clause},
}
```
