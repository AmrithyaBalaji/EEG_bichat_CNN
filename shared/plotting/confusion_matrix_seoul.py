import matplotlib.pyplot as plt
import numpy as np

cm = np.array([[3, 5, 2],
               [4, 2, 5],
               [1, 5, 6]])

class_names = ['Control', 'MeCP2', 'MeCP2+BDNF']
n_classes = len(class_names)

row_totals = cm.sum(axis=1, keepdims=True)
total_samples = cm.sum()
percentages = cm / row_totals * 100

tp = np.diag(cm)
recall = tp / cm.sum(axis=1)
precision = tp / cm.sum(axis=0)
f1 = 2 * precision * recall / (precision + recall)

accuracy = tp.sum() / total_samples
balanced_accuracy = recall.mean()
macro_recall = recall.mean()
macro_precision = precision.mean()
macro_f1 = f1.mean()

fig, ax = plt.subplots(figsize=(9, 9), dpi=300)

im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=cm.max())
cbar = ax.figure.colorbar(im, ax=ax, shrink=0.75)
cbar.ax.set_ylabel('Number of Samples', rotation=-90, va="bottom", fontsize=11)

tick_labels = [f"{i} ({name})" for i, name in enumerate(class_names)]
ax.set_xticks(range(n_classes))
ax.set_yticks(range(n_classes))
ax.set_xticklabels(tick_labels, fontsize=11)
ax.set_yticklabels(tick_labels, fontsize=11)

fig.suptitle('Genotype: organoid-level  classification RF with post',
             fontsize=14, fontweight='bold', y=0.97)
ax.set_title(f'Total Samples: {total_samples}', fontsize=12, pad=35)
ax.xaxis.set_label_position('top')
ax.set_ylabel('True Label', fontsize=12, labelpad=15)

for i in range(n_classes):
    for j in range(n_classes):
        color = "white" if cm[i, j] > cm.max() * 0.6 else "black"
        ax.text(j, i, f"{cm[i, j]}\n({percentages[i, j]:.1f}%)",
                ha="center", va="center", color=color, fontsize=13, fontweight='bold')

ax.text(0.5, -0.12, "Rows: True Label   |   Columns: Predicted Label",
        ha="center", transform=ax.transAxes, fontsize=10)

header = f"{'Class':<14}{'Recall':>16}{'Precision':>16}{'F1':>10}"
rows = [
    f"{f'{i} ({name})':<14}"
    f"{recall[i]*100:>8.1f}% ({tp[i]}/{cm[i].sum()})"
    f"{precision[i]*100:>8.1f}% ({tp[i]}/{cm[:, i].sum()})"
    f"{f1[i]*100:>9.1f}%"
    for i, name in enumerate(class_names)
]
summary = (
    f"Accuracy: {accuracy*100:.1f}% ({tp.sum()}/{total_samples})   "
    f"Balanced Accuracy: {balanced_accuracy*100:.1f}%\n"
    f"Macro Recall: {macro_recall*100:.1f}%   "
    f"Macro Precision: {macro_precision*100:.1f}%   "
    f"Macro F1: {macro_f1*100:.1f}%"
)
metrics_text = "\n".join([header, *rows, "", summary])

fig.text(0.5, 0.06, metrics_text, ha="center", fontsize=9, family='monospace',
         bbox=dict(boxstyle="round,pad=0.8", facecolor="none", edgecolor="gray"))
fig.text(0.5, 0.015, "Labels: 0 = Control, 1 = MeCP2, 2 = MeCP2+BDNF", ha="center", fontsize=10)

fig.subplots_adjust(top=0.82, bottom=0.30)
fig.savefig(r'C:\abalaji\bichat\EEG_bichat_CNN\shared\img\confusion_matrix_genotype_organoid_level_post.png', bbox_inches='tight')
plt.show()