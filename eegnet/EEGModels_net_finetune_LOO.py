import glob, os
import numpy as np
import pandas as pd
from scipy.signal import decimate
from sklearn.model_selection import LeaveOneGroupOut, GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import backend as K
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from EEGModels import EEGNet

ROOT = r"C:\abalaji\bichat\EEG_bichat_CNN\clinical_waveform\datasets\clinical_waveform_datasets_band_noise"
WEIGHTS = r"C:\abalaji\bichat\EEG_bichat_CNN\eegnet\weights\EEGNet-8-2-weights.h5"
N_CHANS, WIN = 22, 512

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


def build_model():
    pre = EEGNet(nb_classes=4, Chans=60, Samples=128, kernLength=32)
    pre.load_weights(WEIGHTS)
    model = EEGNet(nb_classes=2, Chans=N_CHANS, Samples=WIN, kernLength=32, F1=8, D=2, F2=16)
    for lp, ln in zip(pre.layers, model.layers):
        wp, wn = lp.get_weights(), ln.get_weights()
        if wp and len(wp) == len(wn) and all(a.shape == b.shape for a, b in zip(wp, wn)):
            ln.set_weights(wp)
            ln.trainable = False
    return model


def fit(model, Xtr, ytr, Xval, yval, lr, cw):
    model.compile(loss="categorical_crossentropy", optimizer=Adam(lr), metrics=["accuracy"])
    cbs = [EarlyStopping(patience=10, restore_best_weights=True), ReduceLROnPlateau(patience=4)]
    model.fit(Xtr, to_categorical(ytr, 2), validation_data=(Xval, to_categorical(yval, 2)),
              batch_size=32, epochs=50, class_weight=cw, callbacks=cbs, verbose=0)


def majority(probs):
    votes = probs.argmax(axis=1)
    frac = votes.mean()
    if frac == 0.5:
        return int(probs[:, 1].mean() > 0.5)
    return int(frac > 0.5)


results = []
for tr, te in LeaveOneGroupOut().split(X, y, groups):
    K.clear_session()
    held = groups[te][0]

    inner = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    itr, iva = next(inner.split(X[tr], y[tr], groups[tr]))
    Xtr, ytr = X[tr][itr], y[tr][itr]
    Xva, yva = X[tr][iva], y[tr][iva]

    cw = dict(enumerate(compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)))

    model = build_model()
    fit(model, Xtr, ytr, Xva, yva, 1e-3, cw)
    for layer in model.layers:
        layer.trainable = True
    fit(model, Xtr, ytr, Xva, yva, 1e-4, cw)

    probs = model.predict(X[te], verbose=0)
    pred = majority(probs)
    true = int(np.bincount(y[te]).argmax())
    win_acc = (probs.argmax(axis=1) == y[te]).mean()
    results.append((held, true, pred, win_acc))
    print(f"{held}: true={true} pred={pred} window_acc={win_acc:.3f}")

res = pd.DataFrame(results, columns=["patient", "true", "pred", "window_acc"])
print("LOO patient acc (majority vote):", (res.true == res.pred).mean())
print("mean window acc:", res.window_acc.mean())
print(pd.crosstab(res.true, res.pred))