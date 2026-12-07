import glob, os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from EEGModels import EEGNet

ROOT = r"C:\abalaji\bichat\ORIGINAL_DATA\chunks_20"
N_CHANS, N_SAMPLES = 16, 15360

X, y, groups = [], [], []
for label in (0, 1):
    for f in glob.glob(os.path.join(ROOT, str(label), "*.csv")):
        df = pd.read_csv(f)
        df = df.drop(columns=[c for c in df.columns if c.lower() == "label"])
        arr = df.values.astype(np.float32)
        if arr.shape[0] != N_SAMPLES:
            continue
        arr = (arr - arr.mean(axis=0)) / (arr.std(axis=0) + 1e-8)
        X.append(arr.T)
        y.append(label)
        groups.append(os.path.basename(f).split("_chunk_")[0])

X = np.stack(X)[..., np.newaxis]
y = np.array(y)
groups = np.array(groups)

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups))
assert not set(groups[train_idx]) & set(groups[test_idx])

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

cw = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
class_weight = dict(enumerate(cw))

model = EEGNet(nb_classes=2, Chans=N_CHANS, Samples=N_SAMPLES,
               kernLength=128, F1=8, D=2, F2=16, dropoutRate=0.5)
model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])

model.fit(
    X_train, to_categorical(y_train, 2),
    validation_split=0.15,
    batch_size=16,
    epochs=100,
    class_weight=class_weight,
    callbacks=[EarlyStopping(patience=15, restore_best_weights=True),
               ReduceLROnPlateau(patience=5)],
)

probs = model.predict(X_test)
chunk_pred = probs.argmax(axis=1)

test_groups = groups[test_idx]
patient_pred = {p: int(probs[test_groups == p, 1].mean() > 0.5) for p in np.unique(test_groups)}
patient_true = {p: int(y_test[test_groups == p][0]) for p in np.unique(test_groups)}
patient_acc = np.mean([patient_pred[p] == patient_true[p] for p in patient_pred])
print("chunk acc:", (chunk_pred == y_test).mean(), "patient acc:", patient_acc)