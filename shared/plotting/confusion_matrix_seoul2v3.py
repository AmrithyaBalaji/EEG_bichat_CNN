import matplotlib.pyplot as plt
import numpy as np

cm = np.array([[5, 5],
               [3, 8],
               [4, 6]])

true_names = ['Control', 'MeCP2', 'MeCP2+BDNF']
pred_names = ['Control', 'MeCP2']
n_true, n_pred = cm.shape

row_totals = cm.sum(axis=1, keepdims=True)
total_samples = cm.sum()
percentages = cm / row_totals * 100

tp = np.diag(cm[:n_pred])
recall = tp / cm[:n_pred].sum(axis=1)
precision = tp / cm.sum(axis=0)
f1 = 2 * precision * recall / (precision + recall)

known_samples = cm[:n_pred].sum()
accuracy = tp.sum() / known_samples
balanced_accuracy = recall.mean()
macro_precision = precision.mean()
macro_f1 = f1.mean()

fig, ax = plt.subplots(figsize=(8, 9), dpi=300)

im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=cm.max(), aspect='auto')
cbar = ax.figure.colorbar(im, ax=ax, shrink=0.75)
cbar.ax.set_ylabel('Number of Samples', rotation=-90, va="bottom", fontsize=11)

ax.set_xticks(range(n_pred))
ax.set_yticks(range(n_true))
ax.set_xticklabels([f"{i} ({n})" for i, n in enumerate(pred_names)], fontsize=11)
ax.set_yticklabels([f"{i} ({n})" for i, n in enumerate(true_names)], fontsize=11)

fig.suptitle('Genotype: organoid-level classification RF with base and post',
             fontsize=14, fontweight='bold', y=0.97)
ax.set_title(f'Total Samples: {total_samples}', fontsize=12, pad=35)
ax.xaxis.set_label_position('top')
ax.set_xlabel('Predicted Label', fontsize=12, labelpad=10)
ax.set_ylabel('True Label (Input)', fontsize=12, labelpad=15)

for i in range(n_true):
    for j in range(n_pred):
        color = "white" if cm[i, j] > cm.max() * 0.6 else "black"
        ax.text(j, i, f"{cm[i, j]}\n({percentages[i, j]:.1f}%)",
                ha="center", va="center", color=color, fontsize=13, fontweight='bold')

ax.axhline(n_pred - 0.5, color='gray', linestyle='--', linewidth=1)

header = f"{'Class':<16}{'Recall':>18}{'Precision':>18}{'F1':>10}"
rows = [
    f"{f'{i} ({name})':<16}"
    f"{recall[i]*100:>9.1f}% ({tp[i]}/{cm[i].sum()})"
    f"{precision[i]*100:>9.1f}% ({tp[i]}/{cm[:, i].sum()})"
    f"{f1[i]*100:>9.1f}%"
    for i, name in enumerate(pred_names)
]
rows.append(f"{f'2 ({true_names[2]})':<16}{'n/a (not predictable)':>46}")
summary = (
    f"Accuracy (Control+MeCP2): {accuracy*100:.1f}% ({tp.sum()}/{known_samples})   "
    f"Balanced Accuracy: {balanced_accuracy*100:.1f}%\n"
    f"Macro Precision: {macro_precision*100:.1f}%   "
    f"Macro F1: {macro_f1*100:.1f}%\n"
    f"MeCP2+BDNF ({cm[2].sum()} samples): {cm[2, 0]} -> Control, {cm[2, 1]} -> MeCP2"
)
metrics_text = "\n".join([header, *rows, "", summary])

fig.text(0.5, 0.06, metrics_text, ha="center", fontsize=9, family='monospace',
         bbox=dict(boxstyle="round,pad=0.8", facecolor="none", edgecolor="gray"))
fig.text(0.5, 0.015, "Rows: True Label (Input)   |   Columns: Predicted Label",
         ha="center", fontsize=10)

fig.subplots_adjust(top=0.82, bottom=0.30)
fig.savefig(r'C:\abalaji\bichat\EEG_bichat_CNN\shared\img\confusion_matrix_genotype_organoid_level_Basepost.png', bbox_inches='tight')
plt.show()