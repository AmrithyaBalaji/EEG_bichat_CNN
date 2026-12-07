import glob, os
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.signal import decimate
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Conv2D
from EEGModels import EEGNet

tf.keras.utils.set_random_seed(42)
np.random.seed(42)

ROOT = r"C:\abalaji\bichat\ORIGINAL_DATA\chunks_20"
WEIGHTS = r"C:\abalaji\bichat\EEG_bichat_CNN\eegnet\weights\EEGNet-8-2-weights.h5"
N_CHANS, WIN, RAW_LEN = 16, 256, 15360

X, y, groups = [], [], []
dropped = {0: 0, 1: 0}
for label in (0, 1):
    for f in sorted(glob.glob(os.path.join(ROOT, str(label), "*.csv"))):
        df = pd.read_csv(f)
        df = df.drop(columns=[c for c in df.columns if c.lower() == "label"])
        if df.shape[0] != RAW_LEN:
            dropped[label] += 1
            continue
        assert df.shape[1] == N_CHANS, (f, df.shape)
        arr = decimate(df.values.astype(np.float32), 2, axis=0)
        arr = (arr - arr.mean(axis=0)) / (arr.std(axis=0) + 1e-8)
        pid = os.path.basename(f).split("_chunk_")[0]
        for s in range(0, arr.shape[0] - WIN + 1, WIN):
            X.append(arr[s:s + WIN].T)
            y.append(label)
            groups.append(pid)

print("dropped files per class:", dropped)
X = np.stack(X)[..., np.newaxis].astype(np.float32)
y = np.array(y)
groups = np.array(groups)

patient_label = {}
for g, l in zip(groups, y):
    assert patient_label.setdefault(g, l) == l, f"mixed labels for patient {g}"

outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, test_idx = next(outer.split(X, y, groups))
assert not set(groups[train_idx]) & set(groups[test_idx])

inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=0)
tr, va = next(inner.split(X[train_idx], y[train_idx], groups[train_idx]))
tr_idx, va_idx = train_idx[tr], train_idx[va]
assert not set(groups[tr_idx]) & set(groups[va_idx])

X_tr, y_tr = X[tr_idx], y[tr_idx]
X_va, y_va = X[va_idx], y[va_idx]
X_test, y_test = X[test_idx], y[test_idx]
g_test = groups[test_idx]

print("train:", np.bincount(y_tr), "val:", np.bincount(y_va), "test:", np.bincount(y_test))
print("test patients:", len(np.unique(g_test)))

cw = compute_class_weight("balanced", classes=np.unique(y_tr), y=y_tr)
class_weight = dict(enumerate(cw))

pre = EEGNet(nb_classes=4, Chans=60, Samples=128, kernLength=32)
pre.load_weights(WEIGHTS)
pre_conv = next(l for l in pre.layers if type(l) is Conv2D)

model = EEGNet(nb_classes=2, Chans=N_CHANS, Samples=WIN, kernLength=32, F1=8, D=2, F2=16)
new_conv = next(l for l in model.layers if type(l) is Conv2D)
new_conv.set_weights(pre_conv.get_weights())
new_conv.trainable = False
print("transferred layer:", new_conv.name)

def callbacks():
    return [EarlyStopping(patience=10, restore_best_weights=True),
            ReduceLROnPlateau(patience=4)]

Y_tr = to_categorical(y_tr, 2)
Y_va = to_categorical(y_va, 2)

model.compile(loss="categorical_crossentropy", optimizer=Adam(1e-3), metrics=["accuracy"])
model.fit(X_tr, Y_tr, validation_data=(X_va, Y_va), batch_size=32, epochs=50,
          class_weight=class_weight, callbacks=callbacks())

new_conv.trainable = True
model.compile(loss="categorical_crossentropy", optimizer=Adam(1e-4), metrics=["accuracy"])
model.fit(X_tr, Y_tr, validation_data=(X_va, Y_va), batch_size=32, epochs=50,
          class_weight=class_weight, callbacks=callbacks())

probs = model.predict(X_test, batch_size=64)
print("window acc:", (probs.argmax(axis=1) == y_test).mean())

pp = {p: int(probs[g_test == p, 1].mean() > 0.5) for p in np.unique(g_test)}
pt = {p: patient_label[p] for p in pp}
print("patient acc:", np.mean([pp[p] == pt[p] for p in pp]))