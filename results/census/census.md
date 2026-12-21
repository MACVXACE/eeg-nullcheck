# Module C census: the EEG shortcut tax (NC-V2-001)

Generated from `census.json` only. Plan SHA-256 `b6b5fc593362b17841bd198f2ac88cb394086c75de0c01e94f1c438c64affc5a`; signed packet SHA-256 `1388c0cf74958a72775aa01592c29a8b556e64bc6fbd57fc8d5463c3afa50ac6`; manifest `241bc44fa47824aabbbbfafb9a570d864ac20667bc0ed5cfc68acba32dc44e40`.

Every value is copied from a unit `nullcheck-report.json` or from `esfr()` over those reports. No new verdict is defined over the matrix. P7 is a separate panel and does not change the locked P1-P6 `summary_state`.

## D-A `ds004504`: claim cross-subject, fit_scope pooled, 65 subjects, 26888 epochs

| Estimator (P7) | Headline [CI] | Honest [CI] | shortcut_tax_pp [CI] (P2) | P1 | P3 (lookup; subject-ID acc.) | P4 | P5 | P6 | ESFR | ESFR pooled diagnostic | summary_state |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `ts-lr` (P7: N/A (no pretraining)) | 0.901 [0.880, 0.919] | 0.727 [0.660, 0.789] | 17.4 [12.4, 22.7] (RED) | RED | RED (0.995; 0.990) | SKIPPED | SKIPPED (no pre-cue windows (no cue onsets)) | eeg_high GREEN 0.692 | N/A (classical row; not in the FH4 cell set) | N/A (classical row; not in the FH4 cell set) | RED |
| `psd-lr` (P7: N/A (no pretraining)) | 0.833 [0.801, 0.863] | 0.711 [0.658, 0.762] | 12.2 [9.6, 14.8] (RED) | RED | RED (0.934; 0.832) | SKIPPED | SKIPPED (no pre-cue windows (no cue onsets)) | eeg_high GREEN 0.692 | N/A (reference (ESFR denominator, packet §1.3)) | N/A (reference (ESFR denominator, packet §1.3)) | RED |
| `braindecode/cbramod-pretrained` (P7: GREEN) | 0.718 [0.660, 0.770] | 0.624 [0.550, 0.694] | 9.4 [5.3, 14.3] (AMBER) | RED | RED (0.833; 0.613) | SKIPPED | SKIPPED (no pre-cue windows (no cue onsets)) | eeg_high GREEN 0.692 | 0.732 [0.681, 0.788] | N/A (no pooled run: the task reports already measure subject identity) | RED |
| `braindecode/eegpt-pretrained` (P7: GREEN) | 0.798 [0.749, 0.842] | 0.688 [0.616, 0.756] | 11.0 [6.7, 16.0] (RED) | RED | RED (0.899; 0.744) | SKIPPED | SKIPPED (no pre-cue windows (no cue onsets)) | eeg_high GREEN 0.692 | 0.893 [0.852, 0.935] | N/A (no pooled run: the task reports already measure subject identity) | RED |
| `braindecode/labram-pretrained` (P7: AMBER (A2, A3, A4)) | 0.697 [0.655, 0.738] | 0.599 [0.547, 0.650] | 9.8 [7.6, 12.4] (AMBER) | RED | RED (0.776; 0.501) | SKIPPED | SKIPPED (no pre-cue windows (no cue onsets)) | eeg_high GREEN 0.692 | 0.596 [0.548, 0.647] | N/A (no pooled run: the task reports already measure subject identity) | RED |
| `braindecode/STEEGFormer-base` (P7: AMBER (A2, A3)) | 0.748 [0.695, 0.795] | 0.645 [0.580, 0.705] | 10.3 [6.9, 14.6] (RED) | RED | RED (0.862; 0.697) | SKIPPED | SKIPPED (no pre-cue windows (no cue onsets)) | eeg_high GREEN 0.692 | 0.836 [0.797, 0.878] | N/A (no pooled run: the task reports already measure subject identity) | RED |
| `braindecode/signal-jepa` (P7: GREEN) | 0.533 [0.468, 0.598] | 0.492 [0.430, 0.552] | 4.1 [1.3, 7.0] (AMBER) | RED | N/A (0.561; 0.123) | SKIPPED | SKIPPED (no pre-cue windows (no cue onsets)) | eeg_high N/A 0.692 | 0.132 [0.079, 0.194] | N/A (no pooled run: the task reports already measure subject identity) | RED |
| `braindecode/mirepnet-pretrained` (P7: GREEN) | SKIPPED (channel map): 30 of 45 template channels are not in the recording: F5 F1 F2 F6 FT7 FC5 FC3 FC1 FCz FC2 FC4 FC6 FT8 C5 C1 C2 C6 TP7 CP5 CP3 CP1 CPz CP2 CP4 CP6 TP8 P5 P1 P2 P6 | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) |

## D-B `BNCI2014_001`: claim cross-session, fit_scope per-subject, 9 subjects, 2592 epochs

| Estimator (P7) | Headline [CI] | Honest [CI] | shortcut_tax_pp [CI] (P2) | P1 | P3 (lookup; subject-ID acc.) | P4 | P5 | P6 | ESFR | ESFR pooled diagnostic | summary_state |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `ts-lr` (P7: N/A (no pretraining)) | 0.691 [0.576, 0.938] | 0.694 [0.549, 0.917] | -0.3 [-1.7, 6.9] (GREEN) | RED | N/A (not applicable to per-subject models) | GREEN | GREEN (0.486) | eeg_high GREEN 0.472; eog AMBER 0.528 | N/A (classical row; not in the FH4 cell set) | N/A (classical row; not in the FH4 cell set) | RED |
| `psd-lr` (P7: N/A (no pretraining)) | 0.590 [0.542, 0.781] | 0.556 [0.500, 0.819] | 3.5 [-3.8, 8.7] (GREEN) | RED | N/A (not applicable to per-subject models) | GREEN | GREEN (0.497) | eeg_high GREEN 0.472; eog AMBER 0.528 | N/A (reference (ESFR denominator, packet §1.3)) | N/A (reference (ESFR denominator, packet §1.3)) | RED |
| `braindecode/cbramod-pretrained` (P7: GREEN) | 0.507 [0.469, 0.556] | 0.500 [0.486, 0.535] | 0.7 [-2.4, 2.1] (GREEN) | RED | N/A (not applicable to per-subject models) | GREEN | N/A (0.497) | eeg_high N/A 0.472; eog N/A 0.528 | N/A (FM P3 has no subject-ID accuracy: not applicable to per-subject models) | 0.874 [0.840, 0.909] | RED |
| `braindecode/eegpt-pretrained` (P7: GREEN) | 0.500 [0.483, 0.559] | 0.514 [0.493, 0.542] | -1.4 [-3.1, 3.5] (GREEN) | RED | N/A (not applicable to per-subject models) | GREEN | N/A (0.521) | eeg_high N/A 0.472; eog N/A 0.528 | N/A (FM P3 has no subject-ID accuracy: not applicable to per-subject models) | 0.796 [0.718, 0.866] | RED |
| `braindecode/labram-pretrained` (P7: AMBER (A2, A3, A4)) | 0.497 [0.448, 0.538] | 0.500 [0.431, 0.535] | -0.3 [-2.4, 6.6] (GREEN) | RED | N/A (not applicable to per-subject models) | GREEN | N/A (0.497) | eeg_high N/A 0.472; eog N/A 0.528 | N/A (FM P3 has no subject-ID accuracy: not applicable to per-subject models) | 0.552 [0.434, 0.674] | RED |
| `braindecode/STEEGFormer-base` (P7: RED (A2, A3, R1)) | 0.517 [0.472, 0.594] | 0.556 [0.486, 0.583] | -3.8 [-8.0, 2.4] (GREEN) | RED | N/A (not applicable to per-subject models) | GREEN | N/A (0.493) | eeg_high N/A 0.472; eog N/A 0.528 | N/A (FM P3 has no subject-ID accuracy: not applicable to per-subject models) | 0.908 [0.880, 0.939] | RED |
| `braindecode/signal-jepa` (P7: GREEN) | 0.531 [0.528, 0.549] | 0.521 [0.486, 0.562] | 1.0 [-3.1, 4.5] (GREEN) | RED | N/A (not applicable to per-subject models) | GREEN | N/A (0.500) | eeg_high N/A 0.472; eog N/A 0.528 | N/A (FM P3 has no subject-ID accuracy: not applicable to per-subject models) | 0.128 [0.092, 0.168] | RED |
| `braindecode/mirepnet-pretrained` (P7: GREEN) | SKIPPED (channel map): 24 of 45 template channels are not in the recording: F7 F5 F3 F1 F2 F4 F6 F8 FT7 FC5 FC6 FT8 T7 T8 TP7 CP5 CP6 TP8 P7 P5 P3 P4 P6 P8 | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) |

## D-C `Lee2019_MI`: claim cross-session, fit_scope per-subject, 10 subjects, 4000 epochs

| Estimator (P7) | Headline [CI] | Honest [CI] | shortcut_tax_pp [CI] (P2) | P1 | P3 (lookup; subject-ID acc.) | P4 | P5 | P6 | ESFR | ESFR pooled diagnostic | summary_state |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `ts-lr` (P7: N/A (no pretraining)) | 0.704 [0.661, 0.779] | 0.640 [0.565, 0.720] | 6.4 [0.1, 13.5] (AMBER) | RED | N/A (not applicable to per-subject models) | AMBER | GREEN (0.502) | eeg_high AMBER 0.524; emg AMBER 0.531 | N/A (classical row; not in the FH4 cell set) | N/A (classical row; not in the FH4 cell set) | RED |
| `psd-lr` (P7: N/A (no pretraining)) | 0.633 [0.623, 0.685] | 0.623 [0.575, 0.667] | 1.0 [-2.6, 5.8] (GREEN) | RED | N/A (not applicable to per-subject models) | AMBER | SKIPPED (estimator raised ValueError on pre-cue windows: non-positive PSD value; refusing to clip (SPEC §3.5)) | eeg_high AMBER 0.524; emg AMBER 0.531 | N/A (reference (ESFR denominator, packet §1.3)) | N/A (reference (ESFR denominator, packet §1.3)) | RED |
| `braindecode/cbramod-pretrained` (P7: GREEN) | 0.534 [0.500, 0.575] | 0.520 [0.485, 0.540] | 1.4 [-2.4, 7.0] (GREEN) | RED | N/A (not applicable to per-subject models) | AMBER | N/A (0.490) | eeg_high N/A 0.524; emg N/A 0.531 | N/A (FM P3 has no subject-ID accuracy: not applicable to per-subject models) | 0.875 [0.850, 0.901] | RED |
| `braindecode/eegpt-pretrained` (P7: GREEN) | 0.511 [0.490, 0.541] | 0.508 [0.492, 0.525] | 0.4 [-2.0, 2.5] (GREEN) | RED | N/A (not applicable to per-subject models) | AMBER | N/A (0.505) | eeg_high N/A 0.524; emg N/A 0.531 | N/A (FM P3 has no subject-ID accuracy: not applicable to per-subject models) | 0.879 [0.853, 0.908] | RED |
| `braindecode/labram-pretrained` (P7: AMBER (A2, A3, A4)) | 0.509 [0.480, 0.536] | 0.515 [0.480, 0.542] | -0.6 [-2.9, 1.0] (GREEN) | RED | N/A (not applicable to per-subject models) | AMBER | N/A (0.494) | eeg_high N/A 0.524; emg N/A 0.531 | N/A (FM P3 has no subject-ID accuracy: not applicable to per-subject models) | 0.714 [0.639, 0.778] | RED |
| `braindecode/STEEGFormer-base` (P7: AMBER (A2, A3)) | 0.541 [0.512, 0.555] | 0.515 [0.500, 0.535] | 2.6 [-1.7, 5.1] (GREEN) | RED | N/A (not applicable to per-subject models) | AMBER | N/A (0.499) | eeg_high N/A 0.524; emg N/A 0.531 | N/A (FM P3 has no subject-ID accuracy: not applicable to per-subject models) | 0.937 [0.910, 0.962] | RED |
| `braindecode/signal-jepa` (P7: RED (A1, R1)) | 0.512 [0.480, 0.530] | 0.495 [0.450, 0.520] | 1.7 [-1.8, 5.8] (GREEN) | RED | N/A (not applicable to per-subject models) | AMBER | N/A (0.492) | eeg_high N/A 0.524; emg N/A 0.531 | N/A (FM P3 has no subject-ID accuracy: not applicable to per-subject models) | 0.127 [0.059, 0.208] | RED |
| `braindecode/mirepnet-pretrained` (P7: RED (R1)) | SKIPPED (channel map): 9 of 45 template channels are not in the recording: F5 F1 F2 F6 FT7 FCz FT8 P5 P6 | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) | SKIPPED (channel map) |

## Provenance

| Unit | Report SHA-256 | npz SHA-256 | Card SHA | P6 null cache |
|---|---|---|---|---|
| `ds004504/ts-lr` | `d871ff01ac9d` | `n/a` | `n/a` | P6/eeg_high miss |
| `ds004504/psd-lr` | `3964599b3004` | `n/a` | `n/a` | P6/eeg_high hit |
| `ds004504/fm_cbramod-pretrained@f97752d78686` | `81c8b3830359` | `c8e9966f67a5` | `f97752d78686` | P6/eeg_high hit |
| `ds004504/fm_eegpt-pretrained@219dd7b2d1e2` | `ff615a104ffe` | `f247379dafa6` | `219dd7b2d1e2` | P6/eeg_high hit |
| `ds004504/fm_labram-pretrained@c644177b77f7` | `21087ae87d31` | `0813205b4f72` | `c644177b77f7` | P6/eeg_high hit |
| `ds004504/fm_STEEGFormer-base@150c4156e07b` | `6c9e280637c6` | `c5d4f79ddb3a` | `150c4156e07b` | P6/eeg_high hit |
| `ds004504/fm_signal-jepa@d7ce10fd888f` | `4cbf187ab829` | `61895a7153f0` | `d7ce10fd888f` | P6/eeg_high hit |
| `ds004504/fm_mirepnet-pretrained@34af751b8acb` | `n/a` | `n/a` | `34af751b8acb` | n/a |
| `bnci2014_001/ts-lr` | `76eb55b76b80` | `n/a` | `n/a` | P6/eog hit, P6/eeg_high hit |
| `bnci2014_001/psd-lr` | `39c3c82f5c51` | `n/a` | `n/a` | P6/eog hit, P6/eeg_high hit |
| `bnci2014_001/fm_cbramod-pretrained@f97752d78686` | `2bd84460c0b3` | `00f236658ce8` | `f97752d78686` | P6/eog hit, P6/eeg_high hit |
| `bnci2014_001/fm_eegpt-pretrained@219dd7b2d1e2` | `72d4e425aa9d` | `10bad4371d6e` | `219dd7b2d1e2` | P6/eog hit, P6/eeg_high hit |
| `bnci2014_001/fm_labram-pretrained@c644177b77f7` | `b53991e22ac3` | `2990d8ac7aa6` | `c644177b77f7` | P6/eog hit, P6/eeg_high hit |
| `bnci2014_001/fm_STEEGFormer-base@150c4156e07b` | `c52245f0ee0f` | `4de800c5ee02` | `150c4156e07b` | P6/eog hit, P6/eeg_high hit |
| `bnci2014_001/fm_signal-jepa@d7ce10fd888f` | `7449d9ad3625` | `2e1ab0bd0746` | `d7ce10fd888f` | P6/eog hit, P6/eeg_high hit |
| `bnci2014_001/fm_mirepnet-pretrained@34af751b8acb` | `n/a` | `n/a` | `34af751b8acb` | n/a |
| `lee2019_mi/ts-lr` | `870c0141ec43` | `n/a` | `n/a` | P6/emg miss, P6/eeg_high miss |
| `lee2019_mi/psd-lr` | `96df04b90521` | `n/a` | `n/a` | P6/emg hit, P6/eeg_high hit |
| `lee2019_mi/fm_cbramod-pretrained@f97752d78686` | `16696b867501` | `980edc6e48fd` | `f97752d78686` | P6/emg hit, P6/eeg_high hit |
| `lee2019_mi/fm_eegpt-pretrained@219dd7b2d1e2` | `955d928aea2d` | `885bb2b2fab7` | `219dd7b2d1e2` | P6/emg hit, P6/eeg_high hit |
| `lee2019_mi/fm_labram-pretrained@c644177b77f7` | `b77c057fe662` | `038470047f8a` | `c644177b77f7` | P6/emg hit, P6/eeg_high hit |
| `lee2019_mi/fm_STEEGFormer-base@150c4156e07b` | `7651d1b9b87d` | `bcfcd3d68e98` | `150c4156e07b` | P6/emg hit, P6/eeg_high hit |
| `lee2019_mi/fm_signal-jepa@d7ce10fd888f` | `9b64554f8e4c` | `b91d21dcc1f6` | `d7ce10fd888f` | P6/emg hit, P6/eeg_high hit |
| `lee2019_mi/fm_mirepnet-pretrained@34af751b8acb` | `n/a` | `n/a` | `34af751b8acb` | n/a |

Pooled identity runs (pooled representation diagnostic (owner Q6)): `bnci2014_001/pooled-p3_psd-lr`, `bnci2014_001/pooled-p3_fm_cbramod-pretrained@f97752d78686`, `bnci2014_001/pooled-p3_fm_eegpt-pretrained@219dd7b2d1e2`, `bnci2014_001/pooled-p3_fm_labram-pretrained@c644177b77f7`, `bnci2014_001/pooled-p3_fm_STEEGFormer-base@150c4156e07b`, `bnci2014_001/pooled-p3_fm_signal-jepa@d7ce10fd888f`, `lee2019_mi/pooled-p3_psd-lr`, `lee2019_mi/pooled-p3_fm_cbramod-pretrained@f97752d78686`, `lee2019_mi/pooled-p3_fm_eegpt-pretrained@219dd7b2d1e2`, `lee2019_mi/pooled-p3_fm_labram-pretrained@c644177b77f7`, `lee2019_mi/pooled-p3_fm_STEEGFormer-base@150c4156e07b`, `lee2019_mi/pooled-p3_fm_signal-jepa@d7ce10fd888f`.

## Rule 6: classical consistency with v1.0

| Unit | Passed | Values compared | Differences | v1.0 report |
|---|---|---|---|---|
| `ds004504/ts-lr` | True | 5830 | 0 | `results/demo/ds004504/ts-lr/nullcheck-report.json` |
| `ds004504/psd-lr` | True | 5830 | 0 | `results/demo/ds004504/psd-lr/nullcheck-report.json` |
| `bnci2014_001/ts-lr` | True | 3049 | 0 | `results/demo/bnci2014_001/ts-lr/nullcheck-report.json` |
| `bnci2014_001/psd-lr` | True | 3049 | 0 | `results/demo/bnci2014_001/psd-lr/nullcheck-report.json` |
| `lee2019_mi/ts-lr` | True | 3081 | 0 | `results/demo/lee2019_mi/ts-lr/nullcheck-report.json` |
| `lee2019_mi/psd-lr` | True | 2874 | 0 | `results/demo/lee2019_mi/psd-lr/nullcheck-report.json` |

## Rule 7: surprising cells

None.

## Exploratory hypotheses (values only, owner decision S2 = (a))

Each cell's point estimate with its own locked CI, and the difference of point estimates.

### FH1: shortcut_tax_pp, P7-RED vs P7-GREEN FMs on the same dataset

| A | A value [CI] | B | B value [CI] | A - B |
|---|---|---|---|---|
| `braindecode/STEEGFormer-base` D-B | -3.8 [-8.0, 2.4] | `braindecode/cbramod-pretrained` D-B | 0.7 [-2.4, 2.1] | -4.5 (RED - GREEN, pp) |
| `braindecode/STEEGFormer-base` D-B | -3.8 [-8.0, 2.4] | `braindecode/eegpt-pretrained` D-B | -1.4 [-3.1, 3.5] | -2.4 (RED - GREEN, pp) |
| `braindecode/STEEGFormer-base` D-B | -3.8 [-8.0, 2.4] | `braindecode/signal-jepa` D-B | 1.0 [-3.1, 4.5] | -4.9 (RED - GREEN, pp) |

| A | A value [CI] | B | B value [CI] | A - B |
|---|---|---|---|---|
| `braindecode/signal-jepa` D-C | 1.7 [-1.8, 5.8] | `braindecode/cbramod-pretrained` D-C | 1.4 [-2.4, 7.0] | 0.4 (RED - GREEN, pp) |
| `braindecode/signal-jepa` D-C | 1.7 [-1.8, 5.8] | `braindecode/eegpt-pretrained` D-C | 0.4 [-2.0, 2.5] | 1.4 (RED - GREEN, pp) |

D-A: not evaluable: no P7-RED FM on this dataset

### FH2: shortcut_tax_pp, each FM vs the classical decoders

| A | A value [CI] | B | B value [CI] | A - B |
|---|---|---|---|---|
| `braindecode/cbramod-pretrained` D-A | 9.4 [5.3, 14.3] | `ts-lr` D-A | 17.4 [12.4, 22.7] | -8.0 (FM - ts-lr, pp) |
| `braindecode/cbramod-pretrained` D-A | 9.4 [5.3, 14.3] | `psd-lr` D-A | 12.2 [9.6, 14.8] | -2.8 (FM - psd-lr, pp) |
| `braindecode/eegpt-pretrained` D-A | 11.0 [6.7, 16.0] | `ts-lr` D-A | 17.4 [12.4, 22.7] | -6.4 (FM - ts-lr, pp) |
| `braindecode/eegpt-pretrained` D-A | 11.0 [6.7, 16.0] | `psd-lr` D-A | 12.2 [9.6, 14.8] | -1.2 (FM - psd-lr, pp) |
| `braindecode/labram-pretrained` D-A | 9.8 [7.6, 12.4] | `ts-lr` D-A | 17.4 [12.4, 22.7] | -7.6 (FM - ts-lr, pp) |
| `braindecode/labram-pretrained` D-A | 9.8 [7.6, 12.4] | `psd-lr` D-A | 12.2 [9.6, 14.8] | -2.4 (FM - psd-lr, pp) |
| `braindecode/STEEGFormer-base` D-A | 10.3 [6.9, 14.6] | `ts-lr` D-A | 17.4 [12.4, 22.7] | -7.1 (FM - ts-lr, pp) |
| `braindecode/STEEGFormer-base` D-A | 10.3 [6.9, 14.6] | `psd-lr` D-A | 12.2 [9.6, 14.8] | -1.8 (FM - psd-lr, pp) |
| `braindecode/signal-jepa` D-A | 4.1 [1.3, 7.0] | `ts-lr` D-A | 17.4 [12.4, 22.7] | -13.3 (FM - ts-lr, pp) |
| `braindecode/signal-jepa` D-A | 4.1 [1.3, 7.0] | `psd-lr` D-A | 12.2 [9.6, 14.8] | -8.1 (FM - psd-lr, pp) |
| `braindecode/cbramod-pretrained` D-B | 0.7 [-2.4, 2.1] | `ts-lr` D-B | -0.3 [-1.7, 6.9] | 1.0 (FM - ts-lr, pp) |
| `braindecode/cbramod-pretrained` D-B | 0.7 [-2.4, 2.1] | `psd-lr` D-B | 3.5 [-3.8, 8.7] | -2.8 (FM - psd-lr, pp) |
| `braindecode/eegpt-pretrained` D-B | -1.4 [-3.1, 3.5] | `ts-lr` D-B | -0.3 [-1.7, 6.9] | -1.0 (FM - ts-lr, pp) |
| `braindecode/eegpt-pretrained` D-B | -1.4 [-3.1, 3.5] | `psd-lr` D-B | 3.5 [-3.8, 8.7] | -4.9 (FM - psd-lr, pp) |
| `braindecode/labram-pretrained` D-B | -0.3 [-2.4, 6.6] | `ts-lr` D-B | -0.3 [-1.7, 6.9] | 0.0 (FM - ts-lr, pp) |
| `braindecode/labram-pretrained` D-B | -0.3 [-2.4, 6.6] | `psd-lr` D-B | 3.5 [-3.8, 8.7] | -3.8 (FM - psd-lr, pp) |
| `braindecode/STEEGFormer-base` D-B | -3.8 [-8.0, 2.4] | `ts-lr` D-B | -0.3 [-1.7, 6.9] | -3.5 (FM - ts-lr, pp) |
| `braindecode/STEEGFormer-base` D-B | -3.8 [-8.0, 2.4] | `psd-lr` D-B | 3.5 [-3.8, 8.7] | -7.3 (FM - psd-lr, pp) |
| `braindecode/signal-jepa` D-B | 1.0 [-3.1, 4.5] | `ts-lr` D-B | -0.3 [-1.7, 6.9] | 1.4 (FM - ts-lr, pp) |
| `braindecode/signal-jepa` D-B | 1.0 [-3.1, 4.5] | `psd-lr` D-B | 3.5 [-3.8, 8.7] | -2.4 (FM - psd-lr, pp) |
| `braindecode/cbramod-pretrained` D-C | 1.4 [-2.4, 7.0] | `ts-lr` D-C | 6.4 [0.1, 13.5] | -5.0 (FM - ts-lr, pp) |
| `braindecode/cbramod-pretrained` D-C | 1.4 [-2.4, 7.0] | `psd-lr` D-C | 1.0 [-2.6, 5.8] | 0.4 (FM - psd-lr, pp) |
| `braindecode/eegpt-pretrained` D-C | 0.4 [-2.0, 2.5] | `ts-lr` D-C | 6.4 [0.1, 13.5] | -6.0 (FM - ts-lr, pp) |
| `braindecode/eegpt-pretrained` D-C | 0.4 [-2.0, 2.5] | `psd-lr` D-C | 1.0 [-2.6, 5.8] | -0.6 (FM - psd-lr, pp) |
| `braindecode/labram-pretrained` D-C | -0.6 [-2.9, 1.0] | `ts-lr` D-C | 6.4 [0.1, 13.5] | -7.0 (FM - ts-lr, pp) |
| `braindecode/labram-pretrained` D-C | -0.6 [-2.9, 1.0] | `psd-lr` D-C | 1.0 [-2.6, 5.8] | -1.6 (FM - psd-lr, pp) |
| `braindecode/STEEGFormer-base` D-C | 2.6 [-1.7, 5.1] | `ts-lr` D-C | 6.4 [0.1, 13.5] | -3.7 (FM - ts-lr, pp) |
| `braindecode/STEEGFormer-base` D-C | 2.6 [-1.7, 5.1] | `psd-lr` D-C | 1.0 [-2.6, 5.8] | 1.6 (FM - psd-lr, pp) |
| `braindecode/signal-jepa` D-C | 1.7 [-1.8, 5.8] | `ts-lr` D-C | 6.4 [0.1, 13.5] | -4.6 (FM - ts-lr, pp) |
| `braindecode/signal-jepa` D-C | 1.7 [-1.8, 5.8] | `psd-lr` D-C | 1.0 [-2.6, 5.8] | 0.7 (FM - psd-lr, pp) |

### FH3: shortcut_tax_pp within one FM across datasets (confounded by design; descriptive only)

| A | A value [CI] | B | B value [CI] | A - B |
|---|---|---|---|---|
| `braindecode/STEEGFormer-base` D-B | -3.8 [-8.0, 2.4] | `braindecode/STEEGFormer-base` D-A | 10.3 [6.9, 14.6] | -14.1 (D-B - D-A, pp (descriptive only: datasets differ in claim, paradigm, size)) |
| `braindecode/STEEGFormer-base` D-B | -3.8 [-8.0, 2.4] | `braindecode/STEEGFormer-base` D-C | 2.6 [-1.7, 5.1] | -6.4 (D-B - D-C, pp (descriptive only: datasets differ in claim, paradigm, size)) |
| `braindecode/signal-jepa` D-C | 1.7 [-1.8, 5.8] | `braindecode/signal-jepa` D-A | 4.1 [1.3, 7.0] | -2.4 (D-C - D-A, pp (descriptive only: datasets differ in claim, paradigm, size)) |
| `braindecode/signal-jepa` D-C | 1.7 [-1.8, 5.8] | `braindecode/signal-jepa` D-B | 1.0 [-3.1, 4.5] | 0.7 (D-C - D-B, pp (descriptive only: datasets differ in claim, paradigm, size)) |

### FH4: ESFR (D-A task reports; D-B and D-C pooled P3 diagnostic, never merged with D-A)

| FM | D-A | D-B | D-C |
|---|---|---|---|
| `braindecode/cbramod-pretrained` | 0.732 [0.681, 0.788] | 0.874 [0.840, 0.909] | 0.875 [0.850, 0.901] |
| `braindecode/eegpt-pretrained` | 0.893 [0.852, 0.935] | 0.796 [0.718, 0.866] | 0.879 [0.853, 0.908] |
| `braindecode/labram-pretrained` | 0.596 [0.548, 0.647] | 0.552 [0.434, 0.674] | 0.714 [0.639, 0.778] |
| `braindecode/STEEGFormer-base` | 0.836 [0.797, 0.878] | 0.908 [0.880, 0.939] | 0.937 [0.910, 0.962] |
| `braindecode/signal-jepa` | 0.132 [0.079, 0.194] | 0.128 [0.092, 0.168] | 0.127 [0.059, 0.208] |

## Non-claims

- GREEN means "these six probes did not detect a shortcut." It does not mean the result is valid.
- RED means "a shortcut can explain or inflate this score under this evaluation." It does not mean misconduct, and it does not prove the decoder actually used the shortcut.
- P6 measures non-neural shortcut sensitivity. High-band (>40 Hz) scalp EEG mixes muscle activity with neural gamma; EOG mixes eye movement with frontal EEG. NullCheck never claims any band or channel is purely muscle or purely ocular.
- NullCheck does not evaluate, name or score any published paper. Demo results are produced by NullCheck's own default pipelines on public data.
- All probe results are lower bounds on confounding. Shortcuts not covered by P1-P6 can exist.
- P7 GREEN means the target dataset is not in this model card's declared training data. It does not mean these weights never saw it: a dataset missing from a card is not proof of absence.
- P7 RED means the card declares the target dataset, or a corpus containing it, in the data that shaped these weights. It does not show that a downstream score is invalid, and it does not name or score any paper.
- P7 reads only the card's `datasets:` list and its braindecode training-data table. Subject-, session- and validation-level notes are printed verbatim and never change the verdict.
- Context only (owner Q7): no threshold and no verdict. ESFR compares how much subject identity a linear model reads from the frozen embedding versus from log-PSD features under the same split; it does not say that the embedding encodes identity for any other model or task.
- No new verdict is defined over the matrix: locked states, P7 and ESFR are shown side by side (packet §6 rule 4). Census output names model repositories, never papers.

> Design, hypotheses, thresholds and analysis decisions: Varun Bajpai. Implementation assisted by Claude Code under the guardrails in CLAUDE.md. All numbers generated by scripts in this repository.
