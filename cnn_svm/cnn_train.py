"""
CNN feature extractor + classical classifiers (architectures in cnn_model.py).

Replaces eeg_cnn_svm.py, eeg_cnn_svm_split.py and eeg_cnn_filtering.py.

Pipeline per fold:
  1. Train the CNN (ARCH: "cnn2d" or "cnn3d") on the training patients,
     early-stopping on the validation patients.
  2. Extract 128-dim CNN features for every window.
  3. Optionally reduce them with PCA (FEATURE_SETS).
  4. Fit each classifier in CLASSIFIERS (SVM, Random Forest, 1-layer NN) on the
     train+validation patients' features and predict the test patient(s).

Pick the evaluation with SPLIT_MODE:
  "80_20" : one patient-level split, ~20% of patients are the test set.
  "LOO"   : leave-one-patient-out; LOO_PATIENTS = "all" or k per class.

Splits are always by patient. Every window is reported, then windows are
combined per patient (PATIENT_AGG).
Pipeline per chunk: load CSV -> (low-pass) -> z-score each channel over the chunk -> windows.
"""

import glob
import os
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight

from cnn_model import OneLayerNN, build_cnn

# ============================================================
# CONFIG
# ============================================================
SPLIT_MODE = "80_20"        # "LOO" or "80_20"
LOO_PATIENTS = "all"        # LOO only: "all", or an int k = hold out k random patients per class
PATIENT_AGG = "majority"    # how windows become a patient prediction: "majority" or "mean_prob"

ARCH = "cnn2d"              # "cnn2d" or "cnn3d" (scalp-grid 3D CNN)
CLASSIFIERS = ["SVM", "RF", "NN"]
FEATURE_SETS = ["RAW", "PCA"]   # RAW = 128 CNN features, PCA = PCA_COMPONENTS of them
PCA_COMPONENTS = 32

DATA_ROOT = r"C:\abalaji\bichat\ORIGINAL_DATA\chunks_20"   # contains 0/ and 1/
CLASSES = ["0", "1"]
CLASS_NAMES = ["Survived (0)", "Died (1)"]
FS = 256

LOWPASS_CUTOFF = None       # Hz; None = no filtering (eeg_cnn_filtering.py used 100)
LOWPASS_ORDER = 4

WINDOW_SIZE = {"cnn2d": 256, "cnn3d": 4096}[ARCH]   # samples (1 s / 16 s at 256 Hz)
STEP_SIZE = WINDOW_SIZE                             # = WINDOW_SIZE -> no overlap

TEST_FOLDS = 5              # 80_20 only: 1/5 of patients -> test
VAL_FOLDS = 7               # ~15% of the remaining patients -> CNN validation

BATCH_SIZE = {"cnn2d": 64, "cnn3d": 4}[ARCH]       # cnn3d: ~0.4 GB of activations per window
EPOCHS = 25
LR = 5e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 7
MIN_DELTA = 1e-3
PRINT_EPOCHS = None         # None = per-epoch log in 80_20 only; True/False to force

RANDOM_SEED = 42
SAVE_MODELS = True          # CNN + PCA of each fold/split
SAVE_CLASSIFIERS = False    # SVM/RF/NN of each fold (SVM/RF files can be large)
HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "weights"
RESULTS_DIR = HERE / "results"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# DATA
# ============================================================
def patient_of(path):
    return os.path.basename(path).split("_chunk_")[0]


def load_chunk(path):
    """Return (samples, channels) array and channel names; label column dropped."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.drop(columns=[c for c in df.columns if c.lower() == "label"])
    df = df.apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(df.values).all():
        raise ValueError("non-numeric or missing values")
    return df.values.astype(np.float64), list(df.columns)


def zscore_chunk(data):
    """Standardize each channel over the whole chunk (like sklearn StandardScaler)."""
    std = data.std(axis=0)
    return (data - data.mean(axis=0)) / np.where(std == 0, 1.0, std)


def to_windows(data):
    """data: (samples, channels) -> (n_windows, WINDOW_SIZE, channels)."""
    starts = range(0, data.shape[0] - WINDOW_SIZE + 1, STEP_SIZE)
    return np.stack([data[s:s + WINDOW_SIZE] for s in starts]).astype(np.float32)


def load_dataset():
    if LOWPASS_CUTOFF is not None:
        b, a = butter(LOWPASS_ORDER, LOWPASS_CUTOFF / (FS / 2), btype="low")

    X, y, groups = [], [], []
    ref_channels = None
    too_short, skipped = Counter(), []

    for label, class_name in enumerate(CLASSES):
        files = sorted(glob.glob(os.path.join(DATA_ROOT, class_name, "*.csv")))
        if not files:
            print(f"WARNING: no files in {os.path.join(DATA_ROOT, class_name)}")

        for f in files:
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
            if data.shape[0] < WINDOW_SIZE:
                too_short[class_name] += 1
                continue

            if LOWPASS_CUTOFF is not None:
                data = filtfilt(b, a, data, axis=0)
            w = to_windows(zscore_chunk(data))
            X.append(w)
            y.append(np.full(len(w), label, dtype=np.int64))
            groups.extend([patient_of(f)] * len(w))

    if skipped:
        print(f"Skipped {len(skipped)} files, e.g. {skipped[:3]}")
    if too_short:
        print(f"Dropped (shorter than one window) per class: {dict(too_short)}")
    if not X:
        raise RuntimeError("No data loaded. Check DATA_ROOT and WINDOW_SIZE.")

    return np.concatenate(X), np.concatenate(y), np.array(groups), ref_channels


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


# ============================================================
# CNN TRAINING / FEATURES
# ============================================================
def batches(X, y, idx, shuffle, rng=None):
    """Yield (windows (B,1,W,C), labels (B,)) tensors for the rows idx of X, y."""
    order = rng.permutation(idx) if shuffle else idx
    for s in range(0, len(order), BATCH_SIZE):
        b = np.sort(order[s:s + BATCH_SIZE])
        yield torch.from_numpy(X[b]).unsqueeze(1), torch.from_numpy(y[b]).float()


def pos_weight_for(labels):
    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=labels)
    return cw[1] / cw[0]


def train_cnn(X, y, train_idx, val_idx, channels, seed, verbose):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = build_cnn(ARCH, WINDOW_SIZE, channels).to(DEVICE)
    pw = torch.tensor([pos_weight_for(y[train_idx])], dtype=torch.float32, device=DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    def run_epoch(idx, train):
        model.train(train)
        total_loss, correct, total = 0.0, 0, 0
        with torch.set_grad_enabled(train):
            for X_b, y_b in batches(X, y, idx, shuffle=train, rng=rng):
                X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE).unsqueeze(1)
                logits = model(X_b)
                loss = criterion(logits, y_b)
                if train:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                total_loss += loss.item() * len(y_b)
                correct += ((logits > 0).float() == y_b).sum().item()
                total += len(y_b)
        return total_loss / total, correct / total

    best_loss, best_state, no_improve, last_epoch = float("inf"), None, 0, EPOCHS
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(train_idx, True)
        va_loss, va_acc = run_epoch(val_idx, False)
        scheduler.step(va_loss)
        if verbose:
            print(f"    Epoch {epoch:02d}/{EPOCHS}  train {tr_loss:.4f} / {100 * tr_acc:.1f}%  "
                  f"|  val {va_loss:.4f} / {100 * va_acc:.1f}%")

        if va_loss < best_loss - MIN_DELTA:
            best_loss, no_improve = va_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                last_epoch = epoch
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  CNN best val loss {best_loss:.4f}, stopped at epoch {last_epoch}")
    return model


def extract_features(model, X, y, idx):
    model.eval()
    feats = []
    with torch.no_grad():
        for X_b, _ in batches(X, y, idx, shuffle=False):
            feats.append(model.forward_features(X_b.to(DEVICE)).cpu().numpy())
    return np.concatenate(feats)


# ============================================================
# CLASSIFIERS ON CNN FEATURES
# ============================================================
def train_one_layer_nn(X_tr, y_tr, seed, epochs=100, lr=1e-3, weight_decay=1e-3, batch_size=64):
    torch.manual_seed(seed)
    net = OneLayerNN(X_tr.shape[1]).to(DEVICE)
    pw = torch.tensor([pos_weight_for(y_tr)], dtype=torch.float32, device=DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)

    X_t = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
    y_t = torch.tensor(y_tr, dtype=torch.float32, device=DEVICE).unsqueeze(1)
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X_t), device=DEVICE)
        for s in range(0, len(perm), batch_size):
            b = perm[s:s + batch_size]
            optimizer.zero_grad()
            criterion(net(X_t[b]), y_t[b]).backward()
            optimizer.step()
    return net.eval()


def fit_predict(name, X_tr, y_tr, X_te, seed):
    """Fit classifier `name` and return (fitted model, P(class 1) for X_te)."""
    if name == "SVM":
        svm = SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", random_state=seed)
        model = CalibratedClassifierCV(svm, cv=5, ensemble=False).fit(X_tr, y_tr)
        return model, model.predict_proba(X_te)[:, 1]
    if name == "RF":
        model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                       random_state=seed, n_jobs=-1).fit(X_tr, y_tr)
        return model, model.predict_proba(X_te)[:, 1]
    if name == "NN":
        net = train_one_layer_nn(X_tr, y_tr, seed)
        with torch.no_grad():
            logits = net(torch.tensor(X_te, dtype=torch.float32, device=DEVICE))
        return net, torch.sigmoid(logits).cpu().numpy().ravel()
    raise ValueError(f"Unknown classifier {name!r} (use 'SVM', 'RF' or 'NN')")


def save_classifier(model, path_stem):
    if isinstance(model, nn.Module):
        torch.save(model.state_dict(), f"{path_stem}.pt")
    else:
        joblib.dump(model, f"{path_stem}.pkl")


# ============================================================
# REPORTING
# ============================================================
def patient_prediction(p1):
    """p1: P(class 1) of each window of one patient -> (predicted label, score)."""
    if PATIENT_AGG == "majority":
        frac = (p1 > 0.5).mean()
        return int(frac >= 0.5), frac
    if PATIENT_AGG == "mean_prob":
        mean = p1.mean()
        return int(mean > 0.5), mean
    raise ValueError(f"PATIENT_AGG must be 'majority' or 'mean_prob', got {PATIENT_AGG!r}")


def scores(y_true, y_pred, p1):
    auc = roc_auc_score(y_true, p1) if len(np.unique(y_true)) > 1 else np.nan
    return {"acc": (y_true == y_pred).mean(),
            "f1_died": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
            "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "auc": auc}


def report(title, y_true, y_pred, p1):
    s = scores(y_true, y_pred, p1)
    print(f"\n── {title} " + "─" * max(0, 60 - len(title)))
    print(classification_report(y_true, y_pred, labels=[0, 1], target_names=CLASS_NAMES, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    print(f"Confusion (rows=true, cols=pred): {cm.tolist()}")
    print(f"F1 died {s['f1_died']:.4f} | F1 macro {s['f1_macro']:.4f} | AUC {s['auc']:.4f}")
    return s


# ============================================================
# MAIN
# ============================================================
def main():
    torch.backends.cudnn.deterministic = True
    verbose = (SPLIT_MODE == "80_20") if PRINT_EPOCHS is None else PRINT_EPOCHS
    models = [f"{fs}_{clf}" for fs in FEATURE_SETS for clf in CLASSIFIERS]

    print(f"Mode: {SPLIT_MODE}" + (f" ({LOO_PATIENTS} patients)" if SPLIT_MODE == "LOO" else "")
          + f" | arch: {ARCH} | window {WINDOW_SIZE} step {STEP_SIZE} | device: {DEVICE}")
    print("Loading data...")
    X, y, groups, channels = load_dataset()
    pid_label = patient_labels(y, groups)
    print(f"Windows {X.shape} | channels ({len(channels)}): {channels}")
    print(f"Windows per class: {np.bincount(y)} | patients: {len(pid_label)}")

    if SAVE_MODELS or SAVE_CLASSIFIERS:
        MODEL_DIR.mkdir(exist_ok=True)

    test_y, test_groups = [], []
    test_prob = {m: [] for m in models}
    folds = list(make_folds(y, groups, pid_label))

    for i, (tag, train_idx, val_idx, test_idx) in enumerate(folds, 1):
        sets = [set(groups[idx]) for idx in (train_idx, val_idx, test_idx)]
        assert sets[0].isdisjoint(sets[1]) and sets[0].isdisjoint(sets[2]) and sets[1].isdisjoint(sets[2])
        print(f"\n[{i}/{len(folds)}] {tag} | patients train/val/test: "
              f"{len(sets[0])}/{len(sets[1])}/{len(sets[2])} | test windows: {len(test_idx)}")

        seed = RANDOM_SEED + i
        cnn = train_cnn(X, y, train_idx, val_idx, channels, seed, verbose)

        # Classifiers are fit on all non-test patients (train + validation).
        fit_idx = np.concatenate([train_idx, val_idx])
        feats = {"RAW": (extract_features(cnn, X, y, fit_idx), extract_features(cnn, X, y, test_idx))}
        pca = None
        if "PCA" in FEATURE_SETS:
            f_fit, f_test = feats["RAW"]
            pca = PCA(n_components=min(PCA_COMPONENTS, *f_fit.shape), random_state=seed).fit(f_fit)
            feats["PCA"] = (pca.transform(f_fit), pca.transform(f_test))
            print(f"  PCA {pca.n_components_} components: "
                  f"{100 * pca.explained_variance_ratio_.sum():.1f}% variance")

        if SAVE_MODELS:
            torch.save(cnn.state_dict(), MODEL_DIR / f"{ARCH}_{tag}.pt")
            if pca is not None:
                joblib.dump(pca, MODEL_DIR / f"pca_{ARCH}_{tag}.pkl")

        for fs in FEATURE_SETS:
            f_fit, f_test = feats[fs]
            for clf in CLASSIFIERS:
                model, p1 = fit_predict(clf, f_fit, y[fit_idx], f_test, seed)
                test_prob[f"{fs}_{clf}"].append(p1)
                print(f"  {fs}_{clf}: window acc {((p1 > 0.5) == y[test_idx]).mean():.4f}")
                if SAVE_CLASSIFIERS:
                    save_classifier(model, MODEL_DIR / f"{clf.lower()}_{fs}_{ARCH}_{tag}")

        test_y.append(y[test_idx])
        test_groups.append(groups[test_idx])

    y_true = np.concatenate(test_y)
    test_groups = np.concatenate(test_groups)
    patients = np.unique(test_groups)
    pat_true = np.array([pid_label[p] for p in patients])
    pat_table = pd.DataFrame({"patient": patients, "true": pat_true})
    summary = []

    for m in models:
        p1 = np.concatenate(test_prob[m])
        w = report(f"{m} | WINDOW LEVEL", y_true, (p1 > 0.5).astype(int), p1)
        preds = [patient_prediction(p1[test_groups == p]) for p in patients]
        pat_pred = np.array([p for p, _ in preds])
        pat_score = np.array([s for _, s in preds])
        pt = report(f"{m} | PATIENT LEVEL ({PATIENT_AGG})", pat_true, pat_pred, pat_score)
        pat_table[f"{m}_pred"] = pat_pred
        pat_table[f"{m}_score"] = pat_score.round(4)
        summary.append({"model": m,
                        **{f"window_{k}": v for k, v in w.items()},
                        **{f"patient_{k}": v for k, v in pt.items()}})

    summary = pd.DataFrame(summary).set_index("model")
    print(f"\n{'#' * 70}\nSUMMARY ({SPLIT_MODE}, {ARCH}, patient agg: {PATIENT_AGG})\n{'#' * 70}")
    print(summary.round(4).to_string())

    RESULTS_DIR.mkdir(exist_ok=True)
    pat_path = RESULTS_DIR / f"patient_predictions_{ARCH}_{SPLIT_MODE}.csv"
    sum_path = RESULTS_DIR / f"summary_{ARCH}_{SPLIT_MODE}.csv"
    pat_table.to_csv(pat_path, index=False)
    summary.to_csv(sum_path)
    print(f"\nSaved {pat_path}\nSaved {sum_path}")


if __name__ == "__main__":
    main()
