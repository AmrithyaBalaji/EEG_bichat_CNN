import re
import warnings
import zlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

DATA_ROOT = Path(r"C:\abalaji\bichat\ORIGINAL_DATA\chunks_20_lowpass40")
CLINICAL_PATH = Path(r"C:\abalaji\bichat\EEG_bichat_CNN\shared\clinical_data\clinical_data_filtered_new.csv")
OUT_DIR = Path(r"C:\abalaji\bichat\EEG_bichat_CNN\clinical_waveform\datasets\clinical_waveform_datasets_eeg_derived")
PLOT_DIR = OUT_DIR / "plots"

CLASSES = ["0", "1"]
SELECTED_PATIENTS = ["8063", "8064"]
CHUNK_PATIENT = "8064"
SAMPLE_SEED = 42

CLINICAL_ID_COL = "N_PAT"
CLINICAL_FEATURE_COLS = [
    "SEXE",
    "AGE",
    "HTA",
    "Diabète",
    "Obésité",
    "Valeur NSE 1 (µg/L)",
]
CLINICAL_EXPORT_COLS = [
    "N_PAT",
    "SEXE",
    "AGE",
    "HTA",
    "Diabète",
    "Obésité",
    "IMC",
    "Valeur NSE 1 (µg/L)",
    "label",
]
NORMALIZED_CLINICAL_COLS = [
    "CLIN_SEXE",
    "CLIN_AGE",
    "CLIN_HTA",
    "CLIN_DIABETE",
    "CLIN_OBESITE",
    "CLIN_NSE",
]

CHANS = 16
N_CLINICAL = 6
TOTAL_CHANS = 22

TARGET_LENGTH = 15360
FS = 256
DURATION_S = TARGET_LENGTH / FS

EEG_CHANNELS = [
    "Fp1", "C3", "P3", "O1",
    "F7", "T3", "T5", "Cz",
    "Pz", "Fp2", "C4", "P4",
    "O2", "F8", "T4", "T6",
]

ALL_CHANNELS = EEG_CHANNELS + NORMALIZED_CLINICAL_COLS
assert len(ALL_CHANNELS) == TOTAL_CHANS

CLIN_BANDS = [
    (0.5, 4.0),
    (4.0, 8.0),
    (8.0, 13.0),
    (13.0, 20.0),
    (20.0, 30.0),
    (30.0, 45.0),
]

FREQ_SHIFT_HZ = 2.0
BAND_JITTER_HZ = 1.0
BAND_EDGE_HZ = 0.5
BAND_FLOOR = 0.02

AM_DEPTH = 0.8
BURST_RATE_HZ = 0.2
BURST_DURATION_S = (0.5, 2.0)
BURST_AMP_SIGMA = 0.5
BURST_DEPTH = 1.0

AGE_MIN = 18
AGE_MAX = 100

NSE_MIN = 0
NSE_MAX = 100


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

    if CLINICAL_ID_COL not in df.columns:
        raise ValueError(f"Patient ID column '{CLINICAL_ID_COL}' not found in clinical CSV.")

    missing = [col for col in CLINICAL_FEATURE_COLS + CLINICAL_EXPORT_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing clinical columns: {missing}")

    df["_patient_id"] = df[CLINICAL_ID_COL].apply(normalize_patient_id)

    if df["_patient_id"].duplicated().any():
        duplicates = df.loc[df["_patient_id"].duplicated(), "_patient_id"].tolist()
        raise ValueError(f"Duplicate patient IDs in clinical data: {duplicates}")

    for col in CLINICAL_FEATURE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["SEXE"] = df["SEXE"].map({1: 0, 2: 1})

    return df


def normalize_clinical_values(row):
    sexe = float(row["SEXE"])
    age = float(row["AGE"])
    hta = float(row["HTA"])
    diabete = float(row["Diabète"])
    obesite = float(row["Obésité"])
    nse = float(row["Valeur NSE 1 (µg/L)"])

    if any(v not in (0, 1) for v in (sexe, hta, diabete, obesite)):
        raise ValueError("SEXE, HTA, Diabète and Obésité must be coded as 0 or 1.")

    age_norm = np.clip((age - AGE_MIN) / (AGE_MAX - AGE_MIN), 0, 1)

    if nse < 0:
        raise ValueError("NSE cannot be negative.")

    nse_norm = np.clip(
        (np.log1p(nse) - np.log1p(NSE_MIN)) / (np.log1p(NSE_MAX) - np.log1p(NSE_MIN)),
        0,
        1,
    )

    return np.array([sexe, age_norm, hta, diabete, obesite, nse_norm], dtype=np.float32)


def build_normalized_clinical(clinical_df):
    rows = []
    skipped = []

    for _, row in clinical_df.iterrows():
        if row[CLINICAL_FEATURE_COLS].isna().any():
            skipped.append((row["_patient_id"], "missing value"))
            continue
        try:
            values = normalize_clinical_values(row)
        except ValueError as e:
            skipped.append((row["_patient_id"], str(e)))
            continue

        entry = {"N_PAT": row["_patient_id"]}
        entry.update({col: float(v) for col, v in zip(NORMALIZED_CLINICAL_COLS, values)})
        rows.append(entry)

    if skipped:
        print("Skipped patients:", skipped)

    print("Normalized patients:", len(rows))
    return pd.DataFrame(rows)


def make_burst_envelope(rng):
    n_events = rng.poisson(BURST_RATE_HZ * DURATION_S)
    envelope = np.zeros(TARGET_LENGTH)

    for _ in range(n_events):
        start = int(rng.uniform(0, TARGET_LENGTH))
        length = max(int(rng.uniform(*BURST_DURATION_S) * FS), 2)
        amplitude = rng.lognormal(0.0, BURST_AMP_SIGMA)
        end = min(start + length, TARGET_LENGTH)
        envelope[start:end] += amplitude * np.hanning(length)[: end - start]

    peak = envelope.max()
    if peak > 0:
        envelope /= peak

    return envelope


def make_envelope(rng, value):
    burst = make_burst_envelope(rng)
    return (1 + AM_DEPTH * value) * (1 + BURST_DEPTH * burst)


def random_phases(rng):
    phases = rng.uniform(0, 2 * np.pi, TARGET_LENGTH // 2 + 1)
    phases[0] = 0
    if TARGET_LENGTH % 2 == 0:
        phases[-1] = 0
    return phases


def band_gain(freqs, low, high):
    rise = 1 / (1 + np.exp(np.clip(-(freqs - low) / BAND_EDGE_HZ, -50, 50)))
    fall = 1 / (1 + np.exp(np.clip(-(high - freqs) / BAND_EDGE_HZ, -50, 50)))
    return BAND_FLOOR + (1 - BAND_FLOOR) * rise * fall


def phase_randomize(x, phases, gain=1.0):
    spectrum = np.fft.rfft(x, axis=-1)
    shaped = np.abs(spectrum) * gain * np.exp(1j * phases)
    return np.fft.irfft(shaped, n=TARGET_LENGTH, axis=-1)


def generate_clinical_eeg_like(clinical_values, eeg, rng):
    source_idx = rng.choice(eeg.shape[0], size=N_CLINICAL, replace=False)
    phases = random_phases(rng)
    freqs = np.fft.rfftfreq(TARGET_LENGTH, d=1 / FS)

    gains = []
    for i, value in enumerate(clinical_values):
        low, high = CLIN_BANDS[i]
        if i in (1, 5):
            shift = FREQ_SHIFT_HZ * value
            low, high = low + shift, high + shift
        low = max(low + rng.uniform(-BAND_JITTER_HZ, BAND_JITTER_HZ), 0.1)
        high = high + rng.uniform(-BAND_JITTER_HZ, BAND_JITTER_HZ)
        gains.append(band_gain(freqs, low, high))

    shaped = phase_randomize(eeg[source_idx], phases, np.asarray(gains))

    channels = []
    for i, value in enumerate(clinical_values):
        signal = shaped[i]
        scale = signal.std()
        if scale <= 0:
            raise ValueError("Clinical channel has zero variance.")
        channels.append(signal / scale * make_envelope(rng, value))

    return np.asarray(channels, dtype=np.float32), source_idx


def load_eeg_chunk(filepath):
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()
    df = df.drop(columns=[col for col in df.columns if col.lower() == "label"], errors="ignore")

    missing = [col for col in EEG_CHANNELS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing EEG channels in {filepath.name}: {missing}")

    df = df[EEG_CHANNELS].apply(pd.to_numeric, errors="coerce")
    eeg = df.to_numpy(dtype=np.float32)

    if not np.isfinite(eeg).all():
        raise ValueError(f"NaN or infinite EEG values in {filepath.name}")

    eeg = eeg.T

    if eeg.shape[1] > TARGET_LENGTH:
        eeg = eeg[:, :TARGET_LENGTH]
    elif eeg.shape[1] < TARGET_LENGTH:
        warnings.warn(f"{filepath.name}: padding {TARGET_LENGTH - eeg.shape[1]} samples.")
        eeg = np.pad(eeg, ((0, 0), (0, TARGET_LENGTH - eeg.shape[1])), mode="constant")

    return eeg


def all_chunk_files():
    files = []
    for class_name in CLASSES:
        files.extend(sorted((DATA_ROOT / class_name).glob("*.csv")))
    return files


def extract_patient_id(filepath):
    match = re.match(r"(.+?)_chunk_\d+$", filepath.stem, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(f"Unexpected EEG filename: {filepath.name}")
    return normalize_patient_id(match.group(1))


def sample_one_chunk(patient_id, seed):
    candidates = [
        f for f in all_chunk_files()
        if f.name.startswith(f"{patient_id}_chunk_")
    ]
    if not candidates:
        raise ValueError(f"No chunks found for patient {patient_id}.")

    rng = np.random.default_rng(seed)
    return candidates[rng.integers(len(candidates))]


def compute_global_eeg_scale(files):
    stds = []
    for filepath in files:
        try:
            eeg = load_eeg_chunk(filepath)
            stds.append(float(np.median(eeg.std(axis=1))))
        except Exception as e:
            print(f"SKIPPED in scale pass: {filepath.name} | {e}")

    scale = float(np.median(stds))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Global EEG scale is invalid: {scale}")
    return scale


def create_22_channel_eeg(eeg, clinical_values, rng, eeg_scale):
    clinical_signals, source_idx = generate_clinical_eeg_like(clinical_values, eeg, rng)
    combined = np.concatenate([eeg, clinical_signals * eeg_scale], axis=0)
    assert combined.shape == (TOTAL_CHANS, TARGET_LENGTH)
    return combined.astype(np.float32), source_idx


def process_file(filepath, eeg_scale, normalized_values):
    class_name = filepath.parent.name
    output_class_dir = OUT_DIR / class_name
    output_class_dir.mkdir(parents=True, exist_ok=True)

    patient_id = extract_patient_id(filepath)
    if patient_id not in normalized_values:
        raise KeyError(f"Normalized clinical data not found for patient {patient_id}")

    clinical_values = normalized_values[patient_id]
    eeg = load_eeg_chunk(filepath)

    rng = np.random.default_rng(zlib.crc32(filepath.name.encode()))
    eeg_22, source_idx = create_22_channel_eeg(eeg, clinical_values, rng, eeg_scale)

    eeg_std = float(np.median(eeg.std(axis=1)))

    output_path = output_class_dir / f"{filepath.stem}_22ch.csv"
    pd.DataFrame(eeg_22.T, columns=ALL_CHANNELS).to_csv(output_path, index=False)

    manifest_row = {
        "filename": filepath.name,
        "patient_id": patient_id,
        "class": class_name,
        "output_path": str(output_path),
        "eeg_std": eeg_std,
        "clinical_scale": eeg_scale,
        "clinical_source_channels": " ".join(EEG_CHANNELS[j] for j in source_idx),
        "channels": TOTAL_CHANS,
        "samples": TARGET_LENGTH,
    }

    return manifest_row, eeg_22


def plot_traces(eeg_22, title, path):
    time = np.arange(TARGET_LENGTH) / FS

    fig, axes = plt.subplots(TOTAL_CHANS, 1, figsize=(16, 26), sharex=True)

    for i in range(TOTAL_CHANS):
        color = "tab:orange" if i >= CHANS else "tab:blue"
        axes[i].plot(time, eeg_22[i], linewidth=0.5, color=color)
        axes[i].set_ylabel(ALL_CHANNELS[i], fontsize=8, rotation=0, ha="right")
        axes[i].grid(alpha=0.2)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_psd(eeg_22, title, path, fmax=60):
    fig, (ax_eeg, ax_clin) = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

    for i in range(TOTAL_CHANS):
        freqs, pxx = welch(eeg_22[i], fs=FS, nperseg=2 * FS, noverlap=FS)
        ax = ax_eeg if i < CHANS else ax_clin
        ax.semilogy(freqs, pxx, linewidth=0.9, label=ALL_CHANNELS[i])

    ax_eeg.set_title("Original EEG (16 channels)")
    ax_clin.set_title("EEG-derived clinical channels (6)")

    for ax in (ax_eeg, ax_clin):
        ax.set_xlim(0, fmax)
        ax.set_xlabel("Frequency (Hz)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7, ncol=2)

    ax_eeg.set_ylabel("PSD (V²/Hz)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    clinical_df = load_clinical_data()

    raw_selected = clinical_df[clinical_df["_patient_id"].isin(SELECTED_PATIENTS)][CLINICAL_EXPORT_COLS]
    raw_selected.to_csv(OUT_DIR / "selected_patients_clinical.csv", index=False)
    print("Selected patients (raw):")
    print(raw_selected.to_string(index=False))

    normalized_all = build_normalized_clinical(clinical_df)
    normalized_all.to_csv(OUT_DIR / "clinical_normalized_all_patients.csv", index=False)

    normalized_selected = normalized_all[normalized_all["N_PAT"].isin(SELECTED_PATIENTS)]
    normalized_selected.to_csv(OUT_DIR / "selected_patients_clinical_normalized.csv", index=False)
    print("Selected patients (normalized):")
    print(normalized_selected.to_string(index=False))

    missing_selected = [pid for pid in SELECTED_PATIENTS if pid not in set(normalized_selected["N_PAT"])]
    if missing_selected:
        raise KeyError(f"Selected patients missing from normalized data: {missing_selected}")

    normalized_values = {
        row["N_PAT"]: row[NORMALIZED_CLINICAL_COLS].to_numpy(dtype=np.float32)
        for _, row in normalized_all.iterrows()
    }

    eeg_scale = compute_global_eeg_scale(all_chunk_files())
    print("Global EEG scale:", eeg_scale)

    chosen = sample_one_chunk(CHUNK_PATIENT, SAMPLE_SEED)
    print("Selected chunk:", chosen.parent.name, chosen.name)

    manifest_row, eeg_22 = process_file(chosen, eeg_scale, normalized_values)

    manifest_path = OUT_DIR / "sample_manifest.csv"
    pd.DataFrame([manifest_row]).to_csv(manifest_path, index=False)
    print("Manifest:", manifest_path)

    name = chosen.stem
    plot_traces(
        eeg_22,
        f"{name}: 16 EEG + 6 EEG-derived clinical channels",
        PLOT_DIR / f"{name}_traces.png",
    )
    plot_psd(
        eeg_22,
        f"{name}: Welch PSD",
        PLOT_DIR / f"{name}_psd.png",
    )

    print("Plots saved to:", PLOT_DIR)
    print("ALL OPERATIONS COMPLETED.")