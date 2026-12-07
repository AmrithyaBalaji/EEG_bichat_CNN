import os
import glob
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.signal import butter, filtfilt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

DATA_ROOT = r"C:\abalaji\bichat\EEG_bichat_CNN\clinical_waveform\datasets\clinical_waveform_datasets_simple"
FILTERED_ROOT = r"C:\abalaji\bichat\ORIGINAL_DATA\clinical_waveform_datasets_simple_128"
SAVE_FILTERED = True
CLASSES = ["0", "1"]
CHANS = 22
FS = 256
NB_CLASSES = 5
RANDOM_SEED = 42

CHUNK_LENGTH = 15360
WINDOW_SECONDS = 4
WINDOW_LENGTH = FS * WINDOW_SECONDS
WINDOW_STRIDE = WINDOW_LENGTH

LOWPASS_CUTOFF = 100
LOWPASS_ORDER = 4
B_LP, A_LP = butter(LOWPASS_ORDER, LOWPASS_CUTOFF / (FS / 2), btype="low")

BATCH_SIZE = 32
EPOCHS = 50
LR = 1e-3
WEIGHT_DECAY = 0.0
PATIENCE = 10
USE_EARLY_STOPPING = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.backends.cudnn.deterministic = True

def load_one_file(filepath):
    df = pd.read_csv(filepath)
    df = df.drop(columns=[c for c in df.columns if c.strip().lower() == "label"])
    df = df.apply(pd.to_numeric, errors="coerce")
    if df.shape[1] != CHANS:
        raise ValueError(f"Expected {CHANS} channels, got {df.shape[1]} in {filepath}")
    if not np.isfinite(df.values).all():
        raise ValueError(f"Non-numeric or missing values in {filepath}")
    return df

def split_windows(arr):
    n = (arr.shape[1] - WINDOW_LENGTH) // WINDOW_STRIDE + 1
    return [arr[:, i * WINDOW_STRIDE: i * WINDOW_STRIDE + WINDOW_LENGTH] for i in range(n)]

def normalize(w):
    return (w - w.mean(axis=1, keepdims=True)) / (w.std(axis=1, keepdims=True) + 1e-8)

def load_dataset(root):
    X, y, groups = [], [], []
    dropped = Counter()
    for label, class_name in enumerate(CLASSES):
        out_dir = os.path.join(FILTERED_ROOT, class_name)
        if SAVE_FILTERED:
            os.makedirs(out_dir, exist_ok=True)
        for f in sorted(glob.glob(os.path.join(root, class_name, "*.csv"))):
            try:
                df = load_one_file(f)
            except Exception as e:
                print(f"Skipping {f}: {e}")
                continue
            if df.shape[0] != CHUNK_LENGTH:
                dropped[label] += 1
                continue
            filtered = filtfilt(B_LP, A_LP, df.values.astype(np.float64), axis=0)
            if SAVE_FILTERED:
                pd.DataFrame(filtered, columns=df.columns).to_csv(
                    os.path.join(out_dir, os.path.basename(f)), index=False)
            arr = filtered.T
            patient = os.path.basename(f).split("_chunk_")[0]
            for w in split_windows(arr):
                X.append(normalize(w))
                y.append(label)
                groups.append(patient)
    print("dropped files per class:", dict(dropped))
    return X, np.array(y), np.array(groups)

print("Loading data...")
X_list, y, groups = load_dataset(DATA_ROOT)
X = np.stack(X_list)[:, np.newaxis].astype(np.float32)
SAMPLES = X.shape[-1]
print(f"Data shape: {X.shape}, class counts: {np.bincount(y)}, patients: {len(np.unique(groups))}")

patient_label = {}
for g, l in zip(groups, y):
    assert patient_label.setdefault(g, l) == l, f"mixed labels for patient {g}"

outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
pool_idx, test_idx = next(outer.split(X, y, groups))
assert set(groups[pool_idx]).isdisjoint(set(groups[test_idx]))

inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=0)
tr, va = next(inner.split(X[pool_idx], y[pool_idx], groups[pool_idx]))
train_idx, val_idx = pool_idx[tr], pool_idx[va]
assert set(groups[train_idx]).isdisjoint(set(groups[val_idx]))
assert set(groups[train_idx]).isdisjoint(set(groups[test_idx]))
assert set(groups[val_idx]).isdisjoint(set(groups[test_idx]))

X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]
X_test, y_test = X[test_idx], y[test_idx]
print(f"Test patients: {len(np.unique(groups[test_idx]))}")
print(f"Class dist -> train: {np.bincount(y_train)}, val: {np.bincount(y_val)}, test: {np.bincount(y_test)}")

class EEGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_loader = DataLoader(EEGDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(EEGDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(EEGDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

class MaxNormConstraint:
    def __init__(self, max_val, dim=0):
        self.max_val = max_val
        self.dim = dim

    def __call__(self, module):
        with torch.no_grad():
            w = module.weight
            norm = w.norm(2, dim=self.dim, keepdim=True).clamp(min=1e-8)
            desired = torch.clamp(norm, max=self.max_val)
            w *= desired / norm

class DepthwiseConv2d(nn.Module):
    def __init__(self, in_channels, depth_multiplier, kernel_size, bias=False):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels * depth_multiplier,
                              kernel_size=kernel_size, groups=in_channels, bias=bias)

    def forward(self, x):
        return self.conv(x)

class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding=0, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size,
                                   padding=padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class EEGNet(nn.Module):
    def __init__(self, nb_classes, Chans=64, Samples=128,
                 dropoutRate=0.5, kernLength=64, F1=8,
                 D=2, F2=16, norm_rate=0.25, dropoutType='Dropout'):
        super().__init__()

        if dropoutType == 'SpatialDropout2D':
            dropout_cls = nn.Dropout2d
        elif dropoutType == 'Dropout':
            dropout_cls = nn.Dropout
        else:
            raise ValueError("dropoutType must be 'SpatialDropout2D' or 'Dropout'")

        self.conv1 = nn.Conv2d(1, F1, kernel_size=(1, kernLength),
                               padding=(0, kernLength // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)

        self.depthwise = DepthwiseConv2d(F1, D, kernel_size=(Chans, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = dropout_cls(dropoutRate)

        self.separable = SeparableConv2d(F1 * D, F2, kernel_size=(1, 16),
                                         padding=(0, 8), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = dropout_cls(dropoutRate)

        with torch.no_grad():
            flat_dim = self._forward_features(torch.zeros(1, 1, Chans, Samples)).shape[1]

        self.dense = nn.Linear(flat_dim, nb_classes)

        self._depthwise_constraint = MaxNormConstraint(1.0, dim=(1, 2, 3))
        self._dense_constraint = MaxNormConstraint(norm_rate, dim=1)

    def _forward_features(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.depthwise(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)
        x = self.drop1(x)

        x = self.separable(x)
        x = self.bn3(x)
        x = F.elu(x)
        x = self.pool2(x)
        x = self.drop2(x)
        return x.flatten(1)

    def forward(self, x):
        return self.dense(self._forward_features(x))

    def apply_constraints(self):
        self._depthwise_constraint(self.depthwise.conv)
        self._dense_constraint(self.dense)

model = EEGNet(nb_classes=NB_CLASSES, Chans=CHANS, Samples=SAMPLES,
               kernLength=FS // 2, F1=8, D=2, F2=16,
               dropoutRate=0.5, dropoutType='Dropout').to(DEVICE)
print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

class_weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32).to(DEVICE))
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

best_val_loss = float("inf")
best_state = None
no_improve = 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    tr_loss, tr_correct, tr_total = 0.0, 0, 0
    for X_b, y_b in train_loader:
        X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
        optimizer.zero_grad()
        logits = model(X_b)
        loss = criterion(logits, y_b)
        loss.backward()
        optimizer.step()
        model.apply_constraints()
        tr_loss += loss.item() * X_b.size(0)
        tr_correct += (logits.argmax(dim=1) == y_b).sum().item()
        tr_total += y_b.size(0)

    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0
    with torch.no_grad():
        for X_b, y_b in val_loader:
            X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
            logits = model(X_b)
            loss = criterion(logits, y_b)
            val_loss += loss.item() * X_b.size(0)
            val_correct += (logits.argmax(dim=1) == y_b).sum().item()
            val_total += y_b.size(0)

    avg_val_loss = val_loss / val_total
    print(f"Epoch [{epoch:03d}/{EPOCHS}]  "
          f"Train Loss: {tr_loss / tr_total:.4f} Acc: {100.0 * tr_correct / tr_total:.1f}%  |  "
          f"Val Loss: {avg_val_loss:.4f} Acc: {100.0 * val_correct / val_total:.1f}%")

    scheduler.step(avg_val_loss)

    if avg_val_loss < best_val_loss - 1e-4:
        best_val_loss = avg_val_loss
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        no_improve = 0
    else:
        no_improve += 1
        if USE_EARLY_STOPPING and no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

model.load_state_dict(best_state)
torch.save(best_state, "best_eegnet_model.pt")
print(f"Best val loss: {best_val_loss:.4f}")

model.eval()
logits_all = []
with torch.no_grad():
    for X_b, _ in test_loader:
        logits_all.append(model(X_b.to(DEVICE)).cpu())
probs = torch.softmax(torch.cat(logits_all), dim=1).numpy()
y_pred = probs.argmax(axis=1)

print(f"\nWindow/chunk accuracy: {(y_pred == y_test).mean():.4f}")
print(classification_report(y_test, y_pred, target_names=CLASSES, zero_division=0))
print(confusion_matrix(y_test, y_pred))
if len(np.unique(y_test)) > 1:
    print(f"ROC-AUC: {roc_auc_score(y_test, probs[:, 1]):.4f}")

groups_test = groups[test_idx]
patient_true, patient_prob = [], []
for pid in np.unique(groups_test):
    m = groups_test == pid
    patient_true.append(patient_label[pid])
    patient_prob.append(probs[m, 1].mean())

patient_true = np.array(patient_true)
patient_prob = np.array(patient_prob)
patient_pred = (patient_prob > 0.5).astype(int)

print(f"\nPatient-level accuracy: {(patient_true == patient_pred).mean():.4f}")
print(classification_report(patient_true, patient_pred, target_names=CLASSES, zero_division=0))
if len(np.unique(patient_true)) > 1:
    print(f"Patient-level ROC-AUC: {roc_auc_score(patient_true, patient_prob):.4f}")