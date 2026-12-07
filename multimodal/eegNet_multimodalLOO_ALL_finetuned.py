import glob, os
import numpy as np
import pandas as pd
from scipy.signal import decimate
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Input, Dense, Dropout, Concatenate
from tensorflow.keras.models import Model
import sys
sys.path.insert(0, r"C:\abalaji\bichat\EEG_bichat_CNN\eegnet")
from EEGModels import EEGNet

ROOT = r"C:\abalaji\bichat\ORIGINAL_DATA\chunks_20"
WEIGHTS = r"C:\abalaji\bichat\EEG_bichat_CNN\eegnet\weights\EEGNet-8-2-weights.h5"
CLINICAL_PATH = r"C:\abalaji\bichat\EEG_bichat_CNN\shared\clinical_data\clinical_data_labeled_imputed_new.csv"
CLIN_COLS = ["SEXE", "AGE", "HTA", "Diabète", "Obésité", "Valeur NSE 1 (µg/L)"]
N_CHANS, WIN = 16, 512

X, y, groups = [], [], []
for label in (0, 1):
    for f in glob.glob(os.path.join(ROOT, str(label), "*.csv")):
        df = pd.read_csv(f)
        df = df.drop(columns=[c for c in df.columns if c.lower() == "label"])
        arr = df.values.astype(np.float32)
        if arr.shape[0] != 15360:
            continue
        arr = decimate(arr, 2, axis=0)
        arr = (arr - arr.mean(axis=0)) / (arr.std(axis=0) + 1e-8)
        pid = os.path.basename(f).split("_chunk_")[0]
        for s in range(0, arr.shape[0] - WIN + 1, WIN):
            X.append(arr[s:s + WIN].T)
            y.append(label)
            groups.append(pid)

X = np.stack(X)[..., np.newaxis].astype(np.float32)
y = np.array(y)
groups = np.array(groups)

if CLINICAL_PATH.lower().endswith((".xls", ".xlsx")):
    clin_df = pd.read_excel(CLINICAL_PATH)
else:
    clin_df = pd.read_csv(CLINICAL_PATH)
clin_df.columns = clin_df.columns.str.strip()
clin_df["N_PAT"] = clin_df["N_PAT"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
lookup = clin_df.set_index("N_PAT")[CLIN_COLS]
missing = sorted(set(groups) - set(lookup.index))
if missing:
    raise ValueError(f"No clinical row for: {missing}")
C = np.stack([lookup.loc[p].values for p in groups]).astype(np.float32)

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups))
assert not set(groups[train_idx]) & set(groups[test_idx])
X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
C_train = prep.fit_transform(C[train_idx]).astype(np.float32)
C_test = prep.transform(C[test_idx]).astype(np.float32)

cw = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
class_weight = dict(enumerate(cw))

pre = EEGNet(nb_classes=4, Chans=60, Samples=128, kernLength=32)
pre.load_weights(WEIGHTS)

base = EEGNet(nb_classes=2, Chans=N_CHANS, Samples=WIN, kernLength=32, F1=8, D=2, F2=16)

transferred = []
for lp, ln in zip(pre.layers, base.layers):
    wp, wn = lp.get_weights(), ln.get_weights()
    if wp and len(wp) == len(wn) and all(a.shape == b.shape for a, b in zip(wp, wn)):
        ln.set_weights(wp)
        ln.trainable = False
        transferred.append(ln.name)
print("transferred:", transferred)

eeg_feat = base.get_layer("flatten").output
clin_in = Input(shape=(len(CLIN_COLS),), name="clinical")
c = Dense(32, activation="relu")(clin_in)
c = Dropout(0.3)(c)
c = Dense(16, activation="relu")(c)

fused = Concatenate()([eeg_feat, c])
fused = Dense(32, activation="relu")(fused)
fused = Dropout(0.5)(fused)
out = Dense(2, activation="softmax", name="out")(fused)

model = Model(inputs=[base.input, clin_in], outputs=out)

callbacks = [EarlyStopping(patience=10, restore_best_weights=True), ReduceLROnPlateau(patience=4)]
Y_train = to_categorical(y_train, 2)

model.compile(loss="categorical_crossentropy", optimizer=Adam(1e-3), metrics=["accuracy"])
model.fit([X_train, C_train], Y_train, validation_split=0.15, batch_size=32,
          epochs=50, class_weight=class_weight, callbacks=callbacks)

for layer in model.layers:
    layer.trainable = True
model.compile(loss="categorical_crossentropy", optimizer=Adam(1e-4), metrics=["accuracy"])
model.fit([X_train, C_train], Y_train, validation_split=0.15, batch_size=32,
          epochs=50, class_weight=class_weight, callbacks=callbacks)

probs = model.predict([X_test, C_test])
print("window acc:", (probs.argmax(axis=1) == y_test).mean())

tg = groups[test_idx]
pp = {p: int(probs[tg == p, 1].mean() > 0.5) for p in np.unique(tg)}
pt = {p: int(y_test[tg == p][0]) for p in np.unique(tg)}
print("patient acc:", np.mean([pp[p] == pt[p] for p in pp]))