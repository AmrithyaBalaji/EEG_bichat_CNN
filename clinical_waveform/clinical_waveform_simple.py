"""
Simplified version of clinical_waveform_example.py.

For every EEG chunk in DATA_ROOT/0 and DATA_ROOT/1, build 6 extra "clinical" channels
from that chunk's patient's clinical data:
  1. Split 0.5-40 Hz into 6 equal bands (CLIN_BANDS).
  2. FFT one EEG channel.
  3. Build a spectral envelope: 1 everywhere, and inside band i it is
     1 (value 1) or 0.3 (value 0).
  4. Multiply the EEG FFT magnitude by the envelope, with random phases.
  5. Inverse FFT -> new clinical channel (same PSD shape as the EEG).
Result: 16 EEG + 6 clinical = 22 channels.
"""

import argparse
import zlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

DATA_ROOT = Path(r"C:\abalaji\bichat\ORIGINAL_DATA\chunks_20")
CLINICAL_PATH = Path(r"C:\abalaji\bichat\EEG_bichat_CNN\shared\clinical_data\clinical_data_filtered_new.csv")
OUT_DIR = Path(r"C:\abalaji\bichat\EEG_bichat_CNN\clinical_waveform\datasets\clinical_waveform_datasets_simple")

PATIENT = "8064"
SEED = 42

FS = 256
TARGET_LENGTH = 15360

EEG_CHANNELS = [
    "Fp1", "C3", "P3", "O1", "F7", "T3", "T5", "Cz",
    "Pz", "Fp2", "C4", "P4", "O2", "F8", "T4", "T6",
]
CLIN_CHANNELS = ["CLIN_SEXE", "CLIN_AGE", "CLIN_HTA", "CLIN_DIABETE", "CLIN_OBESITE", "CLIN_NSE"]
ALL_CHANNELS = EEG_CHANNELS + CLIN_CHANNELS

EEG_FMIN = 0.5
EEG_FMAX = 40
EDGES = np.linspace(EEG_FMIN, EEG_FMAX, len(CLIN_CHANNELS) + 1)
CLIN_BANDS = list(zip(EDGES[:-1], EDGES[1:]))

ENV_HIGH = 1.0  # envelope height in the band when clinical value = 1
ENV_LOW = 0.3   # envelope height in the band when clinical value = 0

def load_all_clinical_values():
    """Return {patient_id: array of 6 normalized clinical values}."""
    df = pd.read_csv(CLINICAL_PATH)
    df.columns = df.columns.str.strip()
    df["N_PAT"] = df["N_PAT"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()

    values = {}
    for _, row in df.iterrows():
        try:
            sexe = float(row["SEXE"] == 2)
            age = np.clip((float(row["AGE"]) - 18) / (100 - 18), 0, 1)
            hta = float(row["HTA"])
            diabete = float(row["Diabète"])
            obesite = float(row["Obésité"])
            nse = np.clip(np.log1p(float(row["Valeur NSE 1 (µg/L)"])) / np.log1p(100), 0, 1)
        except (ValueError, TypeError):
            continue
        v = np.array([sexe, age, hta, diabete, obesite, nse])
        if np.isfinite(v).all():
            values[row["N_PAT"]] = v
    return values


def all_chunks():
    return sorted(DATA_ROOT.glob("[01]/*_chunk_*.csv"))


def patient_of(path):
    return path.stem.split("_chunk_")[0]


def pick_chunk(patient_id, seed):
    files = [f for f in all_chunks() if patient_of(f) == patient_id]
    rng = np.random.default_rng(seed)
    return files[rng.integers(len(files))]


def load_eeg(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    eeg = df[EEG_CHANNELS].to_numpy(dtype=np.float64).T   # (16, samples)
    eeg = eeg[:, :TARGET_LENGTH]
    if eeg.shape[1] < TARGET_LENGTH:
        eeg = np.pad(eeg, ((0, 0), (0, TARGET_LENGTH - eeg.shape[1])))
    return eeg


def random_phases(rng):
    phases = rng.uniform(0, 2 * np.pi, TARGET_LENGTH // 2 + 1)
    phases[0] = 0    # DC must stay real
    phases[-1] = 0   # Nyquist must stay real (even length)
    return np.exp(1j * phases)


def make_clinical_channels(eeg, clinical_values, rng):
    freqs = np.fft.rfftfreq(TARGET_LENGTH, d=1 / FS)
    source_idx = rng.choice(len(EEG_CHANNELS), size=len(CLIN_CHANNELS), replace=False)

    new_channels = []
    for i, value in enumerate(clinical_values):
        low, high = CLIN_BANDS[i]

        eeg_fft = np.fft.rfft(eeg[source_idx[i]])

        # Envelope: 1 everywhere (keeps the EEG spectrum),
        # inside band i: 1 for value 1, 0.3 for value 0 (in between for age/NSE)
        in_band = (freqs >= low) & (freqs < high)
        envelope = np.ones_like(freqs)
        envelope[in_band] = ENV_LOW + (ENV_HIGH - ENV_LOW) * value

        # Same magnitudes as the EEG FFT, new random phases -> same PSD, not a copy of the EEG
        new_fft = np.abs(eeg_fft) * envelope * random_phases(rng)

        signal = np.fft.irfft(new_fft, n=TARGET_LENGTH)
        new_channels.append(signal)

    return np.array(new_channels), source_idx


def plot_traces(data, title, path):
    t = np.arange(TARGET_LENGTH) / FS
    fig, axes = plt.subplots(len(ALL_CHANNELS), 1, figsize=(16, 26), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(t, data[i], lw=0.5, color="tab:orange" if i >= len(EEG_CHANNELS) else "tab:blue")
        ax.set_ylabel(ALL_CHANNELS[i], fontsize=8, rotation=0, ha="right")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_psd(data, title, path):
    fig, (ax_eeg, ax_clin) = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    for i, name in enumerate(ALL_CHANNELS):
        f, pxx = welch(data[i], fs=FS, nperseg=2 * FS)
        (ax_eeg if i < len(EEG_CHANNELS) else ax_clin).semilogy(f, pxx, lw=0.9, label=name)
    for low, high in CLIN_BANDS:
        ax_clin.axvspan(low, high, alpha=0.05, color="gray")
    ax_eeg.set_title("EEG (16)")
    ax_clin.set_title("Clinical channels (6)")
    for ax in (ax_eeg, ax_clin):
        ax.set_xlim(0, 50)
        ax.set_xlabel("Frequency (Hz)")
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def process_chunk(chunk, clinical_values):
    """Build the 22-channel data for one chunk and save it to OUT_DIR/<class>/."""
    eeg = load_eeg(chunk)
    rng = np.random.default_rng(zlib.crc32(chunk.name.encode()))   # reproducible per chunk
    clin, source_idx = make_clinical_channels(eeg, clinical_values, rng)
    data_22 = np.vstack([eeg, clin]).astype(np.float32)             # (22, samples)

    out_dir = OUT_DIR / chunk.parent.name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{chunk.stem}_22ch.csv"
    pd.DataFrame(data_22.T, columns=ALL_CHANNELS).to_csv(out_csv, index=False)

    manifest_row = {
        "filename": chunk.name,
        "patient_id": patient_of(chunk),
        "class": chunk.parent.name,
        "output_path": str(out_csv),
        "clinical_source_channels": " ".join(EEG_CHANNELS[j] for j in source_idx),
        **dict(zip(CLIN_CHANNELS, clinical_values.round(4))),
    }
    return manifest_row, data_22


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build 22-channel EEG + clinical datasets.")
    parser.add_argument(
        "--patient",
        default=None,
        help="Patient ID to process (e.g. 8064). Omit to process all patients.",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("CLIN_BANDS:", [(round(float(lo), 2), round(float(hi), 2)) for lo, hi in CLIN_BANDS])

    clinical = load_all_clinical_values()
    chunks = all_chunks()

    if args.patient is not None:
        if args.patient not in clinical:
            raise SystemExit(f"No clinical data for patient {args.patient}.")
        chunks = [c for c in chunks if patient_of(c) == args.patient]
        if not chunks:
            raise SystemExit(f"No chunks found for patient {args.patient}.")
        print(f"Mode: single patient {args.patient}")
    else:
        print("Mode: all patients")

    print(f"Chunks to process: {len(chunks)} | patients with clinical data: {len(clinical)}")

    manifest, skipped = [], []
    for n, chunk in enumerate(chunks, 1):
        pid = patient_of(chunk)
        if pid not in clinical:
            skipped.append((chunk.name, "no clinical data"))
            continue
        try:
            row, _ = process_chunk(chunk, clinical[pid])
            manifest.append(row)
        except Exception as e:
            skipped.append((chunk.name, str(e)))
        if n % 100 == 0:
            print(f"  {n}/{len(chunks)}")

    suffix = f"_{args.patient}" if args.patient else ""
    manifest_path = OUT_DIR / f"manifest{suffix}.csv"
    pd.DataFrame(manifest).to_csv(manifest_path, index=False)
    print(f"Processed: {len(manifest)} | skipped: {len(skipped)}")
    if skipped:
        skipped_path = OUT_DIR / f"skipped{suffix}.csv"
        pd.DataFrame(skipped, columns=["filename", "reason"]).to_csv(skipped_path, index=False)
        print("Skipped list:", skipped_path)
    print("Manifest:", manifest_path)

    # Plots for one example chunk (from the chosen patient, or PATIENT by default)
    plot_patient = args.patient or PATIENT
    example = pick_chunk(plot_patient, SEED)
    _, data_22 = process_chunk(example, clinical[plot_patient])
    plot_dir = OUT_DIR / "plots"
    plot_dir.mkdir(exist_ok=True)
    plot_traces(data_22, f"{example.stem}: 16 EEG + 6 clinical", plot_dir / f"{example.stem}_traces.png")
    plot_psd(data_22, f"{example.stem}: Welch PSD", plot_dir / f"{example.stem}_psd.png")
    print("Example plots:", plot_dir)
    print("Done.")
