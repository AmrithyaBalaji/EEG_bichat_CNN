"""
Train and evaluate the multimodal EEGNet (architecture in multimodal_model.py).

Replaces eegNet_multimodal.py (80/20 split), eegNet_multimodalLOO.py (LOO on 5
patients per class) and eegNet_multimodalLOO_ALL.py (LOO on every patient).
Pick the scheme with SPLIT_MODE:

  "80_20" : one patient-level split. ~20% of patients are the test set,
            the rest is split again into train / validation.
  "LOO"   : leave-one-patient-out. Each held-out patient is a fold; the other
            patients are split into train / validation. LOO_PATIENTS picks
            whether every patient is held out or only k random ones per class.

Splits are always by patient. The clinical scaler is fit on the training
patients of each fold only. Patients without complete clinical data are dropped.
Pipeline per chunk: load CSV -> (low-pass) -> chunk portion -> (windows) -> (z-score).
"""

import glob
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from multimodal_model import build_multimodal

# ============================================================
# CONFIG
# ============================================================
SPLIT_MODE = "LOO"          # "LOO" or "80_20"
LOO_PATIENTS = "all"        # LOO only: "all", or an int k = hold out k random patients per class
PATIENT_AGG = "majority"    # how chunks become a patient prediction: "majority" or "mean_prob"

DATA_ROOT = r"C:\abalaji\bichat\ORIGINAL_DATA\chunks_20"   # contains 0/ and 1/
CLASSES = ["0", "1"]
FS = 256
CHUNK_LENGTH = 15360        # chunks of any other length are dropped

CLINICAL_PATH = r"C:\abalaji\bichat\EEG_bichat_CNN\shared\clinical_data\clinical_data_labeled_imputed_new.csv"
CLINICAL_ID_COL = "N_PAT"
CLINICAL_FEATURE_COLS = ["SEXE", "AGE", "HTA", "Diabète", "Obésité", "Valeur NSE 1 (µg/L)"]

LOWPASS_CUTOFF = None       # Hz; None = no filtering
LOWPASS_ORDER = 4
CHUNK_PORTION = "full"      # "full", "first" half, or "second" half of each chunk
WINDOW_SECONDS = None       # None = whole chunk is one sample; e.g. 4 = 4 s windows
NORMALIZE = False           # z-score each EEG channel of each sample

TEST_FOLDS = 5              # 80_20 only: 1/5 of patients -> test
VAL_FOLDS = 5               # 1/5 of the remaining patients -> validation

BATCH_SIZE = 32
EPOCHS = 50
LR = 1e-3
WEIGHT_DECAY = 0.0
PATIENCE = 15
USE_EARLY_STOPPING = True
PRINT_EPOCHS = None         # None = per-epoch log in 80_20 only; True/False to force

RANDOM_SEED = 42
SAVE_MODELS = True          # save best weights of each fold/split
HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "weights"
RESULTS_DIR = HERE / "results"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# DATA
# ============================================================
def normalize_id(value):
    value = str(value).strip()
    return value[:-2] if value.endswith(".0") else value


def patient_of(path):
    return os.path.basename(path).split("_chunk_")[0]


def load_clinical():
    """Return {patient_id: feature vector} for patients with complete clinical data."""
    if CLINICAL_PATH.lower().endswith((".xls", ".xlsx")):
        df = pd.read_excel(CLINICAL_PATH)
    else:
        df = pd.read_csv(CLINICAL_PATH)
    df.columns = df.columns.str.strip()
    missing_cols = [c for c in [CLINICAL_ID_COL] + CLINICAL_FEATURE_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Columns not in {os.path.basename(CLINICAL_PATH)}: {missing_cols}")

    feats = df[CLINICAL_FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
    ids = df[CLINICAL_ID_COL].map(normalize_id)
    complete = feats.notna().all(axis=1)
    return {pid: row.astype(np.float32) for pid, row in zip(ids[complete], feats[complete].to_numpy())}


def load_chunk(path):
    """Return (samples, channels) array and channel names; label column dropped."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.drop(columns=[c for c in df.columns if c.lower() == "label"])
    df = df.apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(df.values).all():
        raise ValueError("non-numeric or missing values")
    return df.values.astype(np.float64), list(df.columns)


def to_windows(arr):
    """arr: (channels, samples) -> list of (channels, window) arrays."""
    half = arr.shape[1] // 2
    if CHUNK_PORTION == "first":
        arr = arr[:, :half]
    elif CHUNK_PORTION == "second":
        arr = arr[:, half:]
    elif CHUNK_PORTION != "full":
        raise ValueError(f"CHUNK_PORTION must be 'full', 'first' or 'second', got {CHUNK_PORTION!r}")

    if WINDOW_SECONDS is None:
        return [arr]
    length = FS * WINDOW_SECONDS
    n = arr.shape[1] // length
    return [arr[:, i * length:(i + 1) * length] for i in range(n)]


def zscore(w):
    return (w - w.mean(axis=1, keepdims=True)) / (w.std(axis=1, keepdims=True) + 1e-8)


def load_dataset(clinical):
    if LOWPASS_CUTOFF is not None:
        b, a = butter(LOWPASS_ORDER, LOWPASS_CUTOFF / (FS / 2), btype="low")

    X, C, y, groups = [], [], [], []
    ref_channels = None
    dropped, skipped, no_clinical = Counter(), [], set()

    for label, class_name in enumerate(CLASSES):
        files = sorted(glob.glob(os.path.join(DATA_ROOT, class_name, "*.csv")))
        if not files:
            print(f"WARNING: no files in {os.path.join(DATA_ROOT, class_name)}")

        for f in files:
            pid = patient_of(f)
            if pid not in clinical:
                no_clinical.add(pid)
                continue
            try:
                data, channels = load_chunk(f)
            except Exception as e:
                skipped.append((os.path.basename(f), str(e)))
                continue
            if ref_channels is None:
                ref_channels = channels
            elif channels != ref_channels:
                skipped.append((os.path.basename(f), "channel names/order differ"))
                continue
            if data.shape[0] != CHUNK_LENGTH:
                dropped[class_name] += 1
                continue

            if LOWPASS_CUTOFF is not None:
                data = filtfilt(b, a, data, axis=0)

            for w in to_windows(data.T):
                X.append((zscore(w) if NORMALIZE else w).astype(np.float32))
                C.append(clinical[pid])
                y.append(label)
                groups.append(pid)

    if no_clinical:
        print(f"Dropped {len(no_clinical)} patients without complete clinical data: {sorted(no_clinical)}")
    if skipped:
        print(f"Skipped {len(skipped)} files, e.g. {skipped[:3]}")
    print(f"Dropped (length != {CHUNK_LENGTH}) per class: {dict(dropped)}")
    if not X:
        raise RuntimeError("No data loaded. Check DATA_ROOT, CLINICAL_PATH and CHUNK_LENGTH.")

    X = np.stack(X)[:, np.newaxis].astype(np.float32)   # (N, 1, chans, samples)
    return X, np.stack(C), np.array(y), np.array(groups), ref_channels


def patient_labels(y, groups):
    labels = {}
    for g, l in zip(groups, y):
        if labels.setdefault(g, l) != l:
            raise ValueError(f"Patient {g} has chunks in more than one class.")
    return labels


# ============================================================
# SPLITS (all by patient)
# ============================================================
def train_val_split(pool_idx, y, groups, seed):
    inner = StratifiedGroupKFold(n_splits=VAL_FOLDS, shuffle=True, random_state=seed)
    tr, va = next(inner.split(np.zeros(len(pool_idx)), y[pool_idx], groups[pool_idx]))
    return pool_idx[tr], pool_idx[va]


def make_folds(y, groups, pid_label):
    """Yield (tag, train_idx, val_idx, test_idx) for the chosen SPLIT_MODE."""
    if SPLIT_MODE == "80_20":
        outer = StratifiedGroupKFold(n_splits=TEST_FOLDS, shuffle=True, random_state=RANDOM_SEED)
        pool_idx, test_idx = next(outer.split(np.zeros(len(y)), y, groups))
        train_idx, val_idx = train_val_split(pool_idx, y, groups, RANDOM_SEED)
        yield "split_80_20", train_idx, val_idx, test_idx

    elif SPLIT_MODE == "LOO":
        patients = np.unique(groups)
        if LOO_PATIENTS != "all":
            rng = np.random.RandomState(RANDOM_SEED)
            chosen = []
            for label in range(len(CLASSES)):
                class_pids = [p for p in patients if pid_label[p] == label]
                if len(class_pids) < LOO_PATIENTS:
                    raise RuntimeError(f"Class {label} has only {len(class_pids)} patients.")
                chosen.extend(rng.choice(class_pids, size=LOO_PATIENTS, replace=False))
            patients = np.array(chosen)

        for i, pid in enumerate(patients, 1):
            test_idx = np.where(groups == pid)[0]
            pool_idx = np.where(groups != pid)[0]
            train_idx, val_idx = train_val_split(pool_idx, y, groups, RANDOM_SEED)
            yield f"LOO_{i:03d}_{pid}", train_idx, val_idx, test_idx

    else:
        raise ValueError(f"SPLIT_MODE must be 'LOO' or '80_20', got {SPLIT_MODE!r}")


def scale_clinical(C, groups, train_idx):
    """Fit a StandardScaler on one row per training patient; apply it to all rows."""
    _, first = np.unique(groups[train_idx], return_index=True)
    scaler = StandardScaler().fit(C[train_idx][first])
    return scaler.transform(C).astype(np.float32)


# ============================================================
# TRAINING / EVALUATION
# ============================================================
def make_loader(X, C, y, shuffle):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(C), torch.from_numpy(y).long())
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


def run_epoch(model, loader, criterion, optimizer=None):
    """One pass over loader; trains if optimizer is given. Returns (loss, accuracy)."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for X_b, C_b, y_b in loader:
            X_b, C_b, y_b = X_b.to(DEVICE), C_b.to(DEVICE), y_b.to(DEVICE)
            logits = model(X_b, C_b)
            loss = criterion(logits, y_b)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                model.apply_constraints()
            total_loss += loss.item() * len(y_b)
            correct += (logits.argmax(1) == y_b).sum().item()
            total += len(y_b)
    return total_loss / total, correct / total


def train_model(X, C, y, train_idx, val_idx, seed, verbose):
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_loader = make_loader(X[train_idx], C[train_idx], y[train_idx], shuffle=True)
    val_loader = make_loader(X[val_idx], C[val_idx], y[val_idx], shuffle=False)

    model = build_multimodal(len(CLASSES), C.shape[1], X.shape[2], X.shape[3], FS).to(DEVICE)
    weights = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y[train_idx])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    best_loss, best_state, no_improve, last_epoch = float("inf"), None, 0, EPOCHS
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion)
        scheduler.step(va_loss)
        if verbose:
            print(f"    Epoch {epoch:03d}/{EPOCHS}  train {tr_loss:.4f} / {100 * tr_acc:.1f}%  "
                  f"|  val {va_loss:.4f} / {100 * va_acc:.1f}%")

        if va_loss < best_loss - 1e-4:
            best_loss, no_improve = va_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if USE_EARLY_STOPPING and no_improve >= PATIENCE:
                last_epoch = epoch
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  best val loss {best_loss:.4f}, stopped at epoch {last_epoch}")
    return model


def predict_proba(model, X, C):
    model.eval()
    out = []
    with torch.no_grad():
        for X_b, C_b, _ in make_loader(X, C, np.zeros(len(X), dtype=np.int64), shuffle=False):
            out.append(torch.softmax(model(X_b.to(DEVICE), C_b.to(DEVICE)), dim=1).cpu())
    return torch.cat(out).numpy()


def patient_prediction(probs):
    """probs: (samples, classes) of one patient -> (predicted label, score for class 1)."""
    if PATIENT_AGG == "mean_prob":
        p1 = probs[:, 1].mean()
        return int(p1 > 0.5), p1
    if PATIENT_AGG == "majority":
        votes = probs.argmax(1)
        return int(np.bincount(votes, minlength=len(CLASSES)).argmax()), votes.mean()
    raise ValueError(f"PATIENT_AGG must be 'mean_prob' or 'majority', got {PATIENT_AGG!r}")


def report(title, y_true, y_pred, p1):
    print(f"\n{'#' * 70}\n{title}\n{'#' * 70}")
    print(f"Accuracy: {(y_true == y_pred).mean():.4f} ({(y_true == y_pred).sum()}/{len(y_true)})")
    print(classification_report(y_true, y_pred, labels=range(len(CLASSES)),
                                target_names=CLASSES, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred, labels=range(len(CLASSES))))
    if len(np.unique(y_true)) > 1:
        print(f"ROC-AUC: {roc_auc_score(y_true, p1):.4f}")


# ============================================================
# MAIN
# ============================================================
def main():
    torch.backends.cudnn.deterministic = True
    verbose = (SPLIT_MODE == "80_20") if PRINT_EPOCHS is None else PRINT_EPOCHS

    print(f"Mode: {SPLIT_MODE}" + (f" ({LOO_PATIENTS} patients)" if SPLIT_MODE == "LOO" else "")
          + f" | device: {DEVICE}")
    print("Loading clinical data...")
    clinical = load_clinical()
    print(f"Patients with complete clinical data: {len(clinical)} | features: {CLINICAL_FEATURE_COLS}")
    print("Loading EEG data...")
    X, C_raw, y, groups, channels = load_dataset(clinical)
    pid_label = patient_labels(y, groups)
    print(f"EEG {X.shape} | clinical {C_raw.shape} | channels ({len(channels)}): {channels}")
    print(f"Samples per class: {np.bincount(y)} | patients: {len(pid_label)}")

    if SAVE_MODELS:
        MODEL_DIR.mkdir(exist_ok=True)

    s_true, s_prob, s_group = [], [], []
    folds = list(make_folds(y, groups, pid_label))

    for i, (tag, train_idx, val_idx, test_idx) in enumerate(folds, 1):
        sets = [set(groups[idx]) for idx in (train_idx, val_idx, test_idx)]
        assert sets[0].isdisjoint(sets[1]) and sets[0].isdisjoint(sets[2]) and sets[1].isdisjoint(sets[2])
        print(f"\n[{i}/{len(folds)}] {tag} | patients train/val/test: "
              f"{len(sets[0])}/{len(sets[1])}/{len(sets[2])} | test samples: {len(test_idx)}")

        C = scale_clinical(C_raw, groups, train_idx)
        model = train_model(X, C, y, train_idx, val_idx, RANDOM_SEED + i, verbose)
        if SAVE_MODELS:
            torch.save(model.state_dict(), MODEL_DIR / f"multimodal_{tag}.pt")

        probs = predict_proba(model, X[test_idx], C[test_idx])
        s_true.append(y[test_idx])
        s_prob.append(probs)
        s_group.append(groups[test_idx])
        print(f"  sample acc: {(probs.argmax(1) == y[test_idx]).mean():.4f}")

    y_true = np.concatenate(s_true)
    probs = np.concatenate(s_prob)
    s_group = np.concatenate(s_group)
    report(f"CHUNK/WINDOW LEVEL ({SPLIT_MODE})", y_true, probs.argmax(1), probs[:, 1])

    rows = []
    for pid in np.unique(s_group):
        pred, p1 = patient_prediction(probs[s_group == pid])
        rows.append({"patient": pid, "true": pid_label[pid], "pred": pred,
                     "score_class1": round(float(p1), 4), "n_samples": int((s_group == pid).sum())})
    pat = pd.DataFrame(rows)
    report(f"PATIENT LEVEL ({SPLIT_MODE}, {PATIENT_AGG})",
           pat["true"].to_numpy(), pat["pred"].to_numpy(), pat["score_class1"].to_numpy())

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"patient_predictions_{SPLIT_MODE}.csv"
    pat.to_csv(out, index=False)
    print(f"\nPatient predictions saved to {out}")


if __name__ == "__main__":
    main()
