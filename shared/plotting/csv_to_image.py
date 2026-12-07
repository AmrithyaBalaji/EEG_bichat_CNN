import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = r"C:\abalaji\bichat\EEG_bichat_CNN\clinical_waveform\datasets\clinical_waveform_datasets_band_noise\0\8063_chunk_001_22ch.csv"
dst = src.rsplit(".", 1)[0] + ".png"

df = pd.read_csv(src).select_dtypes("number")

data = df.to_numpy(dtype=float)
n, ch = data.shape
sd = np.nanstd(data, axis=0)
sd[sd == 0] = 1
z = (data - np.nanmean(data, axis=0)) / sd
gap = 4

fig, ax = plt.subplots(figsize=(16, 12))
for i in range(ch):
    ax.plot(np.arange(n), z[:, i] + (ch - 1 - i) * gap, lw=0.6, color="k")

ax.set_yticks([(ch - 1 - i) * gap for i in range(ch)])
ax.set_yticklabels(df.columns)
ax.set_xlabel("Sample")
ax.set_xlim(0, n - 1)
fig.tight_layout()
fig.savefig(dst, dpi=150)
print(dst)