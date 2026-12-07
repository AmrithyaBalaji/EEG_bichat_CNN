# ================================================================
# COMPLETE EEG + CLINICAL BAND-LIMITED PIPELINE
#
# Original EEG: 16 channels
# Synthetic clinical: 6 channels (band-limited noise, chunk-seeded)
# Final EEG: 22 channels
# Samples per chunk: 15360
# Classes: 0 and 1
# ================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
import re
import warnings
import zlib


# ================================================================
# 1. PATHS AND CONFIGURATION
# ================================================================

DATA_ROOT = Path(r"C:\abalaji\bichat\ORIGINAL_DATA\chunks_20")

CLINICAL_PATH = Path(
    r"C:\abalaji\bichat\EEG_bichat_CNN\shared\clinical_data\clinical_data_filtered_new.csv"
)

OUT_DIR = Path(
    r"C:\abalaji\bichat\EEG_bichat_CNN\clinical_waveform\datasets\clinical_waveform_datasets_band_noise"
)

CLASSES = ["0", "1"]

CHANS = 16
N_CLINICAL = 6
TOTAL_CHANS = 22

TARGET_LENGTH = 15360
FS = 256

CLINICAL_ID_COL = "N_PAT"

CLINICAL_FEATURE_COLS = [
    "SEXE",
    "AGE",
    "HTA",
    "Diabète",
    "Obésité",
    "Valeur NSE 1 (µg/L)"
]

CONTINUOUS_COLS = [
    "AGE",
    "Valeur NSE 1 (µg/L)"
]

EEG_CHANNELS = [
    "Fp1", "C3", "P3", "O1",
    "F7", "T3", "T5", "Cz",
    "Pz", "Fp2", "C4", "P4",
    "O2", "F8", "T4", "T6"
]

# Frequency band (Hz) for each clinical channel, in CLINICAL_CHANNELS order
CLIN_BANDS = [
    (0.5, 4.0),
    (4.0, 8.0),
    (8.0, 13.0),
    (13.0, 20.0),
    (20.0, 30.0),
    (30.0, 45.0),
]

# Age and NSE channels shift their band by this many Hz per unit of value
FREQ_SHIFT_HZ = 2.0

# Strength of the slow random wobble in each channel's envelope
ENVELOPE_WOBBLE = 0.2
ENVELOPE_WOBBLE_BAND = (0.1, 0.5)

AM_DEPTH = 0.8

AGE_MIN = 18
AGE_MAX = 100

NSE_MIN = 0
NSE_MAX = 100

OUT_DIR.mkdir(parents=True, exist_ok=True)


CLINICAL_CHANNELS = [
    "CLIN_SEXE",
    "CLIN_AGE",
    "CLIN_HTA",
    "CLIN_DIABETE",
    "CLIN_OBESITE",
    "CLIN_NSE"
]

ALL_CHANNELS = EEG_CHANNELS + CLINICAL_CHANNELS

assert len(ALL_CHANNELS) == TOTAL_CHANS

def normalize_patient_id(value):

    if pd.isna(value):
        raise ValueError("Missing patient ID.")

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    return value


def load_clinical_data():

    df = pd.read_csv(CLINICAL_PATH)

    df.columns = df.columns.str.strip()

    id_candidates = [
        "Patient_ID",
        "patient_id",
        "PatientID",
        "patient",
        "ID",
        "Id",
        "Numero",
        "Numéro"
    ]

    id_col = CLINICAL_ID_COL

    if id_col is None:

        for candidate in id_candidates:

            if candidate in df.columns:
                id_col = candidate
                break

    if id_col is None or id_col not in df.columns:

        raise ValueError(
            "Patient ID column not found in clinical CSV. "
            "Set CLINICAL_ID_COL to the correct column name."
        )

    required = CLINICAL_FEATURE_COLS + [id_col]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing clinical columns: {missing}"
        )

    df["_patient_id"] = df[id_col].apply(
        normalize_patient_id
    )

    if df["_patient_id"].duplicated().any():

        duplicates = df.loc[
            df["_patient_id"].duplicated(),
            "_patient_id"
        ].tolist()

        raise ValueError(
            f"Duplicate patient IDs in clinical data: {duplicates}"
        )

    # Convert clinical values to numeric
    for col in CLINICAL_FEATURE_COLS:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df["SEXE"] = df["SEXE"].map({1: 0, 2: 1})

    if df[CLINICAL_FEATURE_COLS].isna().any().any():

        raise ValueError(
            "Missing or non-numeric clinical values detected. "
            "Resolve them before processing."
        )

    return df, id_col


# ================================================================
# 4. EXTRACT PATIENT ID FROM EEG FILENAME
# ================================================================

def extract_patient_id(filepath):

    stem = Path(filepath).stem

    match = re.match(
        r"(.+?)_chunk_\d+$",
        stem,
        flags=re.IGNORECASE
    )

    if match is None:

        raise ValueError(
            f"Unexpected EEG filename: {filepath.name}"
        )

    return normalize_patient_id(match.group(1))


# ================================================================
# 5. NORMALIZE CLINICAL FEATURES
# ================================================================

def normalize_clinical_values(row):

    sexe = float(row["SEXE"])
    age = float(row["AGE"])
    hta = float(row["HTA"])
    diabete = float(row["Diabète"])
    obesite = float(row["Obésité"])
    nse = float(row["Valeur NSE 1 (µg/L)"])

    # Validate binary variables
    binary = [
        sexe, hta, diabete, obesite
    ]

    if any(v not in (0, 1) for v in binary):

        raise ValueError(
            "SEXE, HTA, Diabète and Obésité "
            "must be coded as 0 or 1."
        )

    # AGE normalization
    age_norm = np.clip(
        (age - AGE_MIN) / (AGE_MAX - AGE_MIN),
        0,
        1
    )

    # NSE logarithmic normalization
    if nse < 0:
        raise ValueError("NSE cannot be negative.")

    nse_norm = np.clip(
        (
            np.log1p(nse) - np.log1p(NSE_MIN)
        ) / (
            np.log1p(NSE_MAX) - np.log1p(NSE_MIN)
        ),
        0,
        1
    )

    return np.array([
        sexe,
        age_norm,
        hta,
        diabete,
        obesite,
        nse_norm
    ], dtype=np.float32)


# ================================================================
# 6. BAND-LIMITED CLINICAL CHANNEL GENERATION
# ================================================================

def make_band_noise(rng, low, high):

    white = rng.standard_normal(TARGET_LENGTH)

    spectrum = np.fft.rfft(white)

    freqs = np.fft.rfftfreq(
        TARGET_LENGTH,
        d=1 / FS
    )

    spectrum[(freqs < low) | (freqs > high)] = 0

    band = np.fft.irfft(
        spectrum,
        n=TARGET_LENGTH
    )

    return band / band.std()


def make_envelope(rng, value):

    wobble = make_band_noise(rng, *ENVELOPE_WOBBLE_BAND)

    envelope = (
        1 + AM_DEPTH * value
    ) * (
        1 + ENVELOPE_WOBBLE * wobble
    )

    return np.maximum(envelope, 0.1)


def generate_clinical_eeg_like(clinical_values, rng):

    channels = []

    for i, value in enumerate(clinical_values):

        low, high = CLIN_BANDS[i]

        if i in (1, 5):
            shift = FREQ_SHIFT_HZ * value
            low, high = low + shift, high + shift

        noise = make_band_noise(rng, low, high)

        envelope = make_envelope(rng, value)

        channels.append(noise * envelope)

    return np.asarray(
        channels,
        dtype=np.float32
    )


# ================================================================
# 7. READ AND PREPARE EEG CHUNK
# ================================================================

def load_eeg_chunk(filepath):

    df = pd.read_csv(filepath)

    df.columns = df.columns.str.strip()

    # Drop label column
    df = df.drop(
        columns=[
            col for col in df.columns
            if col.lower() == "label"
        ],
        errors="ignore"
    )

    # Check EEG channel availability
    missing = [
        col for col in EEG_CHANNELS
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing EEG channels in {filepath.name}: {missing}"
        )

    # Keep only the 16 EEG channels in correct order
    df = df[EEG_CHANNELS]

    # Convert to numeric
    df = df.apply(
        pd.to_numeric,
        errors="coerce"
    )

    eeg = df.to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(eeg).all():

        raise ValueError(
            f"NaN or infinite EEG values in {filepath.name}"
        )

    # Transpose:
    # (samples, 16) -> (16, samples)
    eeg = eeg.T

    # Adjust signal length
    if eeg.shape[1] > TARGET_LENGTH:

        eeg = eeg[:, :TARGET_LENGTH]

    elif eeg.shape[1] < TARGET_LENGTH:

        warnings.warn(
            f"{filepath.name}: padding "
            f"{TARGET_LENGTH - eeg.shape[1]} samples."
        )

        eeg = np.pad(
            eeg,
            ((0, 0), (0, TARGET_LENGTH - eeg.shape[1])),
            mode="constant"
        )

    return eeg


# ================================================================
# 8. FIXED EEG SCALE AND 22-CHANNEL REPRESENTATION
# ================================================================

def all_chunk_files():

    files = []

    for class_name in CLASSES:

        files.extend(
            sorted((DATA_ROOT / class_name).glob("*.csv"))
        )

    return files


def compute_global_eeg_scale(files):

    stds = []

    for filepath in files:

        try:
            eeg = load_eeg_chunk(filepath)
            stds.append(float(np.median(eeg.std(axis=1))))

        except Exception as e:

            print(
                f"SKIPPED in scale pass: {filepath.name} | {e}"
            )

    scale = float(np.median(stds))

    if not np.isfinite(scale) or scale <= 0:

        raise ValueError(
            f"Global EEG scale is invalid: {scale}"
        )

    return scale


def create_22_channel_eeg(eeg, clinical_values, rng, eeg_scale):

    clinical_signals = generate_clinical_eeg_like(
        clinical_values,
        rng
    ) * eeg_scale

    combined = np.concatenate(
        [eeg, clinical_signals],
        axis=0
    )

    assert combined.shape == (
        TOTAL_CHANS,
        TARGET_LENGTH
    )

    return combined.astype(np.float32)


# ================================================================
# 9. PROCESS ALL PATIENT CHUNKS
# ================================================================

def process_dataset():

    clinical_df, id_col = load_clinical_data()

    clinical_lookup = {
        row["_patient_id"]: row
        for _, row in clinical_df.iterrows()
    }

    eeg_scale = compute_global_eeg_scale(
        all_chunk_files()
    )

    print("Global EEG scale:", eeg_scale)

    manifest = []

    total_processed = 0
    total_skipped = 0

    for class_name in CLASSES:

        class_dir = DATA_ROOT / class_name

        if not class_dir.exists():

            print(
                f"Warning: folder not found: {class_dir}"
            )

            continue

        # Output folder for each class
        output_class_dir = OUT_DIR / class_name

        output_class_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        files = sorted(
            class_dir.glob("*.csv")
        )

        print("\n===================================")
        print("Processing class:", class_name)
        print("Number of chunks:", len(files))
        print("===================================")

        for filepath in files:

            try:

                # Patient ID
                patient_id = extract_patient_id(
                    filepath
                )

                # Find clinical data
                if patient_id not in clinical_lookup:

                    raise KeyError(
                        f"Clinical data not found for patient {patient_id}"
                    )

                row = clinical_lookup[patient_id]

                # Read original EEG
                eeg = load_eeg_chunk(filepath)

                # Normalize clinical features
                clinical_values = normalize_clinical_values(
                    row
                )

                # Generator seeded per chunk, so each chunk gets its own
                # noise realization while the patient's values set the bands
                rng = np.random.default_rng(
                    zlib.crc32(filepath.name.encode())
                )

                # Generate 22 channels
                eeg_22 = create_22_channel_eeg(
                    eeg,
                    clinical_values,
                    rng,
                    eeg_scale
                )

                eeg_std = float(np.median(eeg.std(axis=1)))

                # Save each chunk separately
                output_path = (
                    output_class_dir /
                    f"{filepath.stem}_22ch.csv"
                )

                pd.DataFrame(
                    eeg_22.T,
                    columns=ALL_CHANNELS
                ).to_csv(
                    output_path,
                    index=False
                )

                # Save metadata
                manifest.append({

                    "filename": filepath.name,

                    "patient_id": patient_id,

                    "class": class_name,

                    "output_path": str(output_path),

                    "eeg_std": eeg_std,

                    "clinical_scale": eeg_scale,

                    "channels": TOTAL_CHANS,

                    "samples": TARGET_LENGTH

                })

                total_processed += 1

                if total_processed % 100 == 0:

                    print(
                        f"Processed {total_processed} chunks"
                    )

            except Exception as e:

                total_skipped += 1

                print(
                    f"SKIPPED: {filepath.name} | {e}"
                )

    # Save manifest
    manifest_df = pd.DataFrame(manifest)

    manifest_path = OUT_DIR / "dataset_manifest.csv"

    manifest_df.to_csv(
        manifest_path,
        index=False
    )

    print("\n===================================")
    print("PROCESSING COMPLETED")
    print("===================================")

    print("Processed:", total_processed)
    print("Skipped:", total_skipped)

    print("Manifest:", manifest_path)

    print("Output directory:", OUT_DIR)

    print("\nClass distribution:")

    if len(manifest_df) > 0:

        print(
            manifest_df["class"].value_counts()
        )

    return manifest_df


# ================================================================
# 10. VISUALIZE SYNTHETIC CHANNELS
# ================================================================

def visualize_synthetic_channels(eeg_22):

    time = np.arange(
        TARGET_LENGTH
    ) / FS

    fig, axes = plt.subplots(
        6, 1,
        figsize=(14, 12),
        sharex=True
    )

    for i in range(6):

        axes[i].plot(
            time,
            eeg_22[16 + i],
            linewidth=0.8
        )

        axes[i].set_ylabel(
            CLINICAL_CHANNELS[i]
        )

        axes[i].grid(alpha=0.3)

    axes[-1].set_xlabel("Time (seconds)")

    fig.suptitle(
        "Six Synthetic Clinical Band-Limited Channels"
    )

    plt.tight_layout()
    plt.show()


# ================================================================
# 11. VISUALIZE ALL 22 CHANNELS
# ================================================================

def visualize_all_channels(eeg_22):

    time = np.arange(
        TARGET_LENGTH
    ) / FS

    fig, axes = plt.subplots(
        22, 1,
        figsize=(16, 25),
        sharex=True
    )

    for i in range(22):

        axes[i].plot(
            time,
            eeg_22[i],
            linewidth=0.6
        )

        axes[i].set_ylabel(
            ALL_CHANNELS[i],
            fontsize=8
        )

        if i >= 16:

            axes[i].set_facecolor(
                "#fff5e6"
            )

        axes[i].grid(alpha=0.2)

    axes[-1].set_xlabel("Time (seconds)")

    fig.suptitle(
        "16 Original EEG + 6 Synthetic Clinical Channels"
    )

    plt.tight_layout()
    plt.show()


# ================================================================
# 12. MAIN
# ================================================================

if __name__ == "__main__":

    # Process complete dataset
    manifest = process_dataset()

    # Visualize the first successfully processed chunk
    if len(manifest) > 0:

        first_file = manifest.iloc[0]["output_path"]

        example = pd.read_csv(first_file).to_numpy().T

        print("\nExample output shape:", example.shape)

        visualize_synthetic_channels(example)

        visualize_all_channels(example)

    print("\nALL OPERATIONS COMPLETED.")