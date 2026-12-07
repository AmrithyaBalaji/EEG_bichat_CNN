# EEG_bichat_CNN

Predicting patient outcome — **survived (0)** vs **died (1)** — from EEG recordings,
alone and combined with clinical data.

Each recording is split into **60-second chunks** of **16 EEG channels** sampled at
**256 Hz** (15,360 samples per chunk). Every model here splits train, validation and
test **by patient**, so no patient's data appears in more than one set.

## Data

The EEG data is **not** in this repository:

| What | Location |
|---|---|
| EEG chunks | `C:\abalaji\bichat\ORIGINAL_DATA\chunks_20\0\` (survived) and `\1\` (died) |
| Chunk file name | `<patient id>_chunk_<n>.csv` — one column per channel (`Fp1`, `C3`, … `T6`), optional `label` column |
| Clinical data | `shared/clinical_data/` (in the repo) |

The default clinical file is `clinical_data_labeled_imputed_new.csv`. It is the only
one that covers all 95 EEG patients with no missing values. Features used:
`SEXE`, `AGE`, `HTA`, `Diabète`, `Obésité`, `Valeur NSE 1 (µg/L)`.

## Environment

Scripts run in the `venv_train` virtual environment (`C:\abalaji\bichat\venv_train`):
PyTorch (CUDA), scikit-learn, SciPy, pandas, matplotlib; TensorFlow/Keras for the
`EEGModels*` scripts; `transformers`, `peft` and `datasets` for `lora/`.

```powershell
C:\abalaji\bichat\venv_train\Scripts\Activate.ps1
python eegnet\eegnet_train.py
```

## Layout

```
EEG_bichat_CNN/
├── eegnet/              EEGNet on EEG only
├── multimodal/          EEGNet + clinical MLP
├── cnn_svm/             CNN features → SVM / Random Forest / 1-layer NN
├── clinical_only/       Models on clinical data alone
├── clinical_waveform/   Clinical data encoded as extra EEG-like channels
├── vae/                 Variational autoencoder on EEG
├── lora/                LoRA fine-tuning of a small language model on EEG features
├── shared/
│   ├── clinical_data/   Clinical spreadsheets and VM files
│   ├── plotting/        Confusion-matrix and CSV-to-image scripts
│   ├── img/             Saved figures
│   └── gpu_check.py     Checks that PyTorch sees the GPU
└── archive/             Superseded scripts, kept for reference
```

Each experiment folder has a `logs/` folder of earlier console output. Trained weights
go to `<experiment>/weights/` and predictions to `<experiment>/results/`.

## Main training scripts

`eegnet/`, `multimodal/` and `cnn_svm/` each have a **model file** (architecture
only) and a **train file** (data loading, splits, training, evaluation). All settings
are constants at the top of the train file.

| Experiment | Model file | Train file |
|---|---|---|
| EEGNet | `eegnet/eegnet_model.py` | `eegnet/eegnet_train.py` |
| Multimodal EEGNet | `multimodal/multimodal_model.py` | `multimodal/multimodal_train.py` |
| CNN + classifiers | `cnn_svm/cnn_model.py` | `cnn_svm/cnn_train.py` |

### Shared settings

```python
SPLIT_MODE   = "LOO"        # "LOO" = leave one patient out, "80_20" = one patient-level split
LOO_PATIENTS = "all"        # LOO only: "all", or k = hold out k random patients per class
PATIENT_AGG  = "mean_prob"  # combine a patient's windows: "mean_prob" or "majority"
```

- **80_20:** ~20% of patients are the test set; the rest are split again into
  train and validation (for early stopping).
- **LOO:** each held-out patient is one fold, so `LOO_PATIENTS = "all"` trains one
  model per patient.

Preprocessing switches: `LOWPASS_CUTOFF` (Hz, `None` = off), `CHUNK_PORTION`
(`"full"`, `"first"`, `"second"` half), `WINDOW_SECONDS` / `WINDOW_SIZE`
(`None` = whole chunk), `NORMALIZE` (z-score per channel).

Every run prints window-level and patient-level reports (classification report,
confusion matrix, ROC-AUC) and saves patient predictions to `results/`.

### Experiment-specific notes

- **`eegnet_train.py`** — defaults: 40 Hz low-pass, 4 s windows, z-scored. The number
  of channels comes from the data, so it also runs on the 22-channel
  `clinical_waveform` datasets (point `DATA_ROOT` at one).
- **`multimodal_train.py`** — defaults: full 60 s chunks, no filtering, majority vote.
  The clinical scaler is fit on the training patients of each fold only. Patients
  without complete clinical data are dropped and listed.
- **`cnn_train.py`** — trains the CNN, extracts 128 features per window, then fits
  every classifier in `CLASSIFIERS` (`"SVM"`, `"RF"`, `"NN"`) on every feature set in
  `FEATURE_SETS` (`"RAW"`, `"PCA"`).
  - `ARCH = "cnn2d"` (1 s windows) or `"cnn3d"` (16 s windows on a 16×16 scalp grid).
    The 3D CNN needs ~0.4 GB of GPU memory per window, hence batch size 4.
  - Defaults to `80_20`: full LOO trains a CNN and six classifiers per patient, and
    the SVM is slow on ~100k windows. Try `LOO_PATIENTS = 5` first.
  - `SAVE_CLASSIFIERS = False` by default; SVM/RF files can be large.

## Other scripts

| Script | What it does |
|---|---|
| `clinical_waveform/clinical_waveform_simple.py` | Builds 22-channel CSVs: 16 EEG + 6 synthetic clinical channels. Each clinical value attenuates one 6.6 Hz band (0.5–40 Hz split into 6) of a phase-randomized EEG channel: gain 0.3 for value 0, 1.0 for value 1. Run `--patient 8064` for one patient, no argument for all. |
| `clinical_waveform/clinical_waveform_example.py` | Earlier, more elaborate encoding (physiological bands, amplitude modulation, bursts) for one example chunk. |
| `multimodal/eegNet_multimodalLOO-clinical.py` | Writes `.npy` datasets with clinical values appended as constant / noisy channels (~2.5 GB each). |
| `multimodal/eegNet_multimodalLOO_ALL_finetuned.py` | Keras: fine-tunes pretrained EEGNet weights (`eegnet/weights/EEGNet-8-2-weights.h5`) with a clinical branch. |
| `eegnet/EEGModels*.py` | Keras EEGNet (`EEGModels.py`) and training / fine-tuning scripts that use it. |
| `clinical_only/clinical_data_processing_rf.py` | Labels, filters and imputes the clinical spreadsheet (produces the `*_new.csv` files), then trains a random forest. |
| `clinical_only/clinicalData_gaussian.py` | Naive Bayes, logistic regression and random forest on clinical data with leave-one-out CV. |
| `vae/vae_eeg.py`, `vae/VAEEG.py` | VAE on EEG; classifies patients from the latent space. |
| `lora/lora.py` | LoRA fine-tuning of `Qwen/Qwen2.5-0.5B` on EEG band-power features. |
| `shared/plotting/confusion_matrix*.py` | Plots a hard-coded confusion matrix to `shared/img/`. |

## Not tracked in git

Ignored because they are generated or large (see `.gitignore`):
`clinical_waveform/datasets/` (~8 GB), `*/results/`, `*/weights/` (except the
pretrained `eegnet/weights/EEGNet-8-2-weights.h5`), `cnn_svm/models_v4/`,
`cnn_svm/models_v5_kfold/`.

## Known gaps

- Paths are hard-coded to `C:\abalaji\bichat\...`; update `DATA_ROOT` and the
  clinical paths if the data lives elsewhere. Scripts in `archive/` still point to
  `D:\abalaji\...` (an older machine) and are not maintained.
- The new train files have only been smoke-tested (1 epoch); no full results yet.
