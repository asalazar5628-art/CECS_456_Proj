"""Compact figures for the report (run after src/compare.py):  python report/make_figures.py"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from common import CLASSES, SHORT  # noqa: E402

NAMES = [SHORT[c] for c in CLASSES]
R = os.path.join(ROOT, "results")

# Fig 1: both test confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0))
for ax, (m, lab) in zip(axes, [("cnn", "Model A: SimpleCNN"), ("resnet18", "Model B: ResNet-18")]):
    met = json.load(open(os.path.join(R, m, "metrics.json")))
    cm = np.array(met["confusion_matrix"])
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=11,
                    color="white" if cm[i, j] > cm.sum(1)[i] / 2 else "black")
    ax.set_xticks(range(3), NAMES, fontsize=8); ax.set_yticks(range(3), NAMES, fontsize=8)
    ax.set_xlabel("predicted", fontsize=8); ax.set_ylabel("true", fontsize=8)
    ax.set_title(f"{lab}\nacc {met['accuracy']:.3f}, macro-F1 {met['macro_f1']:.3f}", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_confusion.png"), dpi=200); plt.close(fig)

# Fig 4: Grad-CAM, clean row of each model stacked
rows = []
for m in ["cnn", "resnet18"]:
    im = Image.open(os.path.join(R, m, "gradcam.png")).convert("RGB")
    rows.append(im)
w = min(r.size[0] for r in rows)
rows = [r.resize((w, int(r.size[1] * w / r.size[0]))) for r in rows]
canvas = Image.new("RGB", (w * 2, rows[0].size[1]), "white")
for k, r in enumerate(rows):
    canvas.paste(r, (k * w, 0))
canvas.save(os.path.join(HERE, "fig_gradcam.png"))
print("wrote report figures")
