import os
import glob
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

DATA_ROOT = r"C:\abalaji\bichat\ORIGINAL_DATA\chunks_20"
CLINICAL_PATH = r"C:\abalaji\bichat\EEG_bichat_CNN\shared\clinical_data\clinical_data_labeled_imputed_new.csv"
OUT_DIR = r"C:\abalaji\bichat\EEG_bichat_CNN\multimodal\datasets"

CLINICAL_FEATURE_COLS = ["SEXE", "AGE", "HTA", "Diabète", "Obésité",
                          "Valeur NSE 1 (µg/L)"]
CONTINUOUS_COLS = ["AGE", "Valeur NSE 1 (µg/L)"]

CLASSES = ["0", "1"]
CHANS = 16
TARGET_LENGTH = 15360
NOISE_STD = 1.0
SEED = 42
BATCH = 64


def load_chunk(path):
    df = pd.read_csv(path)
    for col in df.columns:
        if col.strip().lower() == "label":
            df = df.drop(columns=[col])
            break
    df = df.apply(pd.to_numeric, errors="coerce")
    arr = df.values.T
    if arr.shape[0] != CHANS:
        raise ValueError(f"expected {CHANS} channels, got {arr.shape[0]}")
    return arr.astype(np.float32)


def load_eeg():
    chunks, labels, pids = [], [], []
    for label, cls in enumerate(CLASSES):
        for path in sorted(glob.glob(os.path.join(DATA_ROOT, cls, "*.csv"))):
            try:
                arr = load_chunk(path)
            except Exception as e:
                print(f"Skipping {path}: {e}")
                continue
            if arr.shape[1] != TARGET_LENGTH:
                continue
            chunks.append(arr)
            labels.append(label)
            pids.append(os.path.basename(path).split("_")[0])
    return np.stack(chunks), np.array(labels, dtype=np.int64), np.array(pids)


def load_clinical(pids):
    if CLINICAL_PATH.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(CLINICAL_PATH)
    else:
        df = pd.read_csv(CLINICAL_PATH)
    df.columns = df.columns.str.strip()
    df["N_PAT"] = df["N_PAT"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    if set(df["SEXE"].dropna().unique()) <= {1, 2}:
        df["SEXE"] = df["SEXE"].map({1: 0, 2: 1})   # 1/2 coding -> 0/1
    lookup = df.set_index("N_PAT")[CLINICAL_FEATURE_COLS]

    missing = sorted(set(pids) - set(lookup.index))
    if missing:
        raise ValueError(f"No clinical row for patients: {missing}")

    cont_idx = [i for i, c in enumerate(CLINICAL_FEATURE_COLS) if c in CONTINUOUS_COLS]
    bin_idx = [i for i, c in enumerate(CLINICAL_FEATURE_COLS) if c not in CONTINUOUS_COLS]

    raw = np.stack([lookup.loc[p].values for p in pids]).astype(np.float32)
    assert np.isin(raw[:, bin_idx], [0, 1]).all(), "binary clinical columns must be 0/1"

    patient_table = lookup.loc[np.unique(pids)].values.astype(np.float32)
    scaler = StandardScaler().fit(patient_table[:, cont_idx])

    out = np.empty_like(raw)
    out[:, bin_idx] = 2.0 * raw[:, bin_idx] - 1.0
    out[:, cont_idx] = scaler.transform(raw[:, cont_idx])
    return out


def write_dataset(path, X, clin, noise_std, rng):
    n, n_clin = len(X), clin.shape[1]
    out = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32,
        shape=(n, 1, CHANS + n_clin, TARGET_LENGTH)
    )
    for i in range(0, n, BATCH):
        xb = X[i:i + BATCH]
        rows = np.repeat(clin[i:i + BATCH, :, None], TARGET_LENGTH, axis=2)
        if noise_std > 0:
            rows = rows + noise_std * rng.standard_normal(rows.shape).astype(np.float32)
        out[i:i + BATCH, 0, :CHANS] = xb
        out[i:i + BATCH, 0, CHANS:] = rows
    out.flush()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading EEG...")
    X, y, pids = load_eeg()
    print(f"EEG: {X.shape}  labels: {np.bincount(y)}  patients: {len(np.unique(pids))}")

    print("Loading clinical...")
    clin = load_clinical(pids)
    print(f"Clinical: {clin.shape}")

    constant_path = os.path.join(OUT_DIR, "dataset_constant.npy")
    noisy_path = os.path.join(OUT_DIR, "dataset_noisy.npy")

    print("Writing constant dataset (step 2)...")
    write_dataset(constant_path, X, clin, 0.0, None)

    print("Writing noisy dataset (step 3)...")
    write_dataset(noisy_path, X, clin, NOISE_STD, np.random.default_rng(SEED))

    np.save(os.path.join(OUT_DIR, "labels.npy"), y)
    np.save(os.path.join(OUT_DIR, "patient_ids.npy"), pids)
    np.save(os.path.join(OUT_DIR, "clinical_encoded.npy"), clin)

    meta = {
        "shape": [int(len(X)), 1, CHANS + clin.shape[1], TARGET_LENGTH],
        "eeg_rows": CHANS,
        "clinical_rows": CLINICAL_FEATURE_COLS,
        "continuous_cols": CONTINUOUS_COLS,
        "binary_encoding": "-1/+1",
        "noise_std": NOISE_STD,
        "seed": SEED,
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()