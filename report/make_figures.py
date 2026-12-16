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

# Sample images: 4 training images per class
import pandas as pd  # noqa: E402
df = pd.read_csv(os.path.join(ROOT, "splits", "split.csv"))
fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.6))
for r, c in enumerate(CLASSES):
    paths = df[(df["class"] == c) & (df.split == "train")].filepath.sample(4, random_state=1)
    for k, p in enumerate(paths):
        ax = axes[r, k]
        ax.imshow(Image.open(os.path.join(ROOT, p))); ax.set_xticks([]); ax.set_yticks([])
        if k == 0:
            ax.set_ylabel(SHORT[c], fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_samples.png"), dpi=150); plt.close(fig)

# Misclassified test images of both models
items = []
for m, lab in [("cnn", "Model A"), ("resnet18", "Model B")]:
    p = pd.read_csv(os.path.join(R, m, "test_predictions.csv"))
    w = p[p.label != p.pred]
    for _, row in w.iterrows():
        conf = row[[f"p_{n}" for n in NAMES]].max()
        items.append((lab, row.filepath, NAMES[int(row.pred)], NAMES[int(row.label)], conf))
fig, axes = plt.subplots(1, len(items), figsize=(2.0 * len(items), 2.6), squeeze=False)
for ax, (lab, p, pr, tr, cf) in zip(axes[0], items):
    ax.imshow(Image.open(os.path.join(ROOT, p))); ax.axis("off")
    ax.set_title(f"{lab}\npred {pr} ({cf:.0%})\ntrue {tr}", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_errors.png"), dpi=150); plt.close(fig)
print("wrote sample and error figures")
