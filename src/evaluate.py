"""Evaluate a trained model on the held-out TEST split.

    python src/evaluate.py --model cnn
    python src/evaluate.py --model resnet18

Writes to results/<model>/:
  metrics.json            accuracy, macro-F1, per-class report, confusion matrix,
                          and the same metrics under each synthetic field shift
  confusion_matrix.png    counts + row-normalised
  errors.png              misclassified test images (pred / true / confidence)
  test_predictions.csv    one row per test image
  gradcam.png             where the model looks (one image per class)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from common import NUM_CLASSES, CLASSES, RESULTS_DIR, ROOT, SHORT, get_device, set_seed
from dataset import LeafDataset, build_transforms
from field_shift import SHIFTS
from models import CONFIGS
from train import get_norm

NAMES = [SHORT[c] for c in CLASSES]


@torch.no_grad()
def predict(model, df, tf, device, shift=None, seed=0, batch=32):
    """Return softmax probabilities for every row of df (optionally perturbed)."""
    model.eval()
    probs = []
    for s in range(0, len(df), batch):
        xs = []
        for k, p in enumerate(df.filepath.iloc[s:s + batch]):
            img = Image.open(os.path.join(ROOT, p)).convert("RGB")
            if shift is not None:
                img = shift(img, np.random.default_rng(seed * 100000 + s + k))   # deterministic
            xs.append(tf(img))
        probs.append(torch.softmax(model(torch.stack(xs).to(device)), 1).cpu())
    return torch.cat(probs).numpy()


def plot_confusion(cm, path, title):
    cmn = cm / cm.sum(1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, mat, fmt, t in [(axes[0], cm, "d", "counts"), (axes[1], cmn, ".2f", "row-normalised (recall)")]:
        ax.imshow(mat, cmap="Blues", vmin=0)
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                v = mat[i, j]
                ax.text(j, i, format(v, fmt), ha="center", va="center",
                        color="white" if (v > mat.max() / 2) else "black", fontsize=11)
        ax.set_xticks(range(NUM_CLASSES), NAMES, fontsize=8); ax.set_yticks(range(NUM_CLASSES), NAMES, fontsize=8)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(t)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_errors(df, probs, path, title, max_n=12):
    pred = probs.argmax(1)
    wrong = np.where(pred != df.label.values)[0]
    if len(wrong) == 0:
        fig = plt.figure(figsize=(5, 1)); plt.axis("off")
        plt.text(0.5, 0.5, "no misclassified test images", ha="center", va="center")
        fig.savefig(path, dpi=150); plt.close(fig); return
    wrong = wrong[np.argsort(-probs[wrong].max(1))][:max_n]   # most confident mistakes first
    cols = min(6, len(wrong)); rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.5 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(Image.open(os.path.join(ROOT, df.filepath.iloc[i])))
        ax.set_title(f"pred {NAMES[pred[i]]} ({probs[i].max():.0%})\ntrue {NAMES[df.label.iloc[i]]}", fontsize=8)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def last_conv_layer(model, name):
    return model.layer4 if name == "resnet18" else model.features[-1]


def gradcam(model, layer, x, cls):
    """Grad-CAM (Selvaraju et al., 2017) for one image tensor x [1,3,H,W]."""
    acts, grads = {}, {}

    def fwd_hook(module, inputs, output):
        acts["a"] = output
        output.register_hook(lambda g: grads.__setitem__("g", g))   # gradient w.r.t. feature map

    h = layer.register_forward_hook(fwd_hook)
    model.zero_grad()
    x = x.clone().requires_grad_(True)
    model(x)[0, cls].backward()
    h.remove()
    w = grads["g"].mean((2, 3), keepdim=True)
    cam = F.relu((w * acts["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().cpu().numpy()


def plot_gradcam(model, name, df, tf, device, path, shift_name="background"):
    model.eval()
    layer = last_conv_layer(model, name)
    picks = [df.index[df.label == k][0] for k in range(NUM_CLASSES)]
    fig, axes = plt.subplots(2, NUM_CLASSES, figsize=(2.7 * NUM_CLASSES, 5.6))
    for col, i in enumerate(picks):
        img = Image.open(os.path.join(ROOT, df.filepath[i])).convert("RGB")
        for row, im in enumerate([img, SHIFTS[shift_name](img, np.random.default_rng(i))]):
            x = tf(im).unsqueeze(0).to(device)
            cam = gradcam(model, layer, x, int(df.label[i]))
            ax = axes[row, col]
            ax.imshow(im.resize(cam.shape[::-1])); ax.imshow(cam, cmap="jet", alpha=0.4); ax.axis("off")
            with torch.no_grad():
                p = torch.softmax(model(x), 1)[0].cpu().numpy()
            ax.set_title(f"{'clean' if row == 0 else shift_name}: true {NAMES[df.label[i]]}\n"
                         f"pred {NAMES[p.argmax()]} ({p.max():.0%})", fontsize=8)
    fig.suptitle(f"{name}: Grad-CAM (red = regions driving the true-class score)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(args):
    set_seed(0)
    device = get_device()
    cfg = CONFIGS[args.model]
    out_dir = os.path.join(RESULTS_DIR, args.model)
    model = cfg["build"]().to(device)
    model.load_state_dict(torch.load(os.path.join(out_dir, "best.pt"), map_location=device))
    mean, std = get_norm(cfg)
    tf = build_transforms(cfg["img_size"], mean, std, train=False)
    df = LeafDataset("test", tf).df
    y = df.label.values

    results = {"model": args.model, "n_test": int(len(df)), "shifts": {}}
    for sname, fn in SHIFTS.items():
        probs = predict(model, df, tf, device, shift=fn)
        pred = probs.argmax(1)
        cm = confusion_matrix(y, pred, labels=list(range(NUM_CLASSES)))
        entry = {"accuracy": float(accuracy_score(y, pred)),
                 "macro_f1": float(f1_score(y, pred, average="macro")),
                 "confusion_matrix": cm.tolist(),
                 "per_class": classification_report(y, pred, labels=list(range(NUM_CLASSES)), target_names=NAMES,
                                                    output_dict=True, zero_division=0)}
        results["shifts"][sname] = entry
        print(f"{sname:10s}  acc {entry['accuracy']:.4f}  macro-F1 {entry['macro_f1']:.4f}  cm {cm.tolist()}")
        if sname == "clean":
            results.update({k: entry[k] for k in ["accuracy", "macro_f1", "confusion_matrix", "per_class"]})
            plot_confusion(cm, os.path.join(out_dir, "confusion_matrix.png"),
                           f"{args.model}: test set (n={len(df)})  acc {entry['accuracy']:.3f}  macro-F1 {entry['macro_f1']:.3f}")
            plot_errors(df, probs, os.path.join(out_dir, "errors.png"), f"{args.model}: misclassified test images")
            out = df[["filepath", "class", "label"]].copy()
            out["pred"] = pred
            for k, n in enumerate(NAMES):
                out[f"p_{n}"] = probs[:, k].round(4)
            out.to_csv(os.path.join(out_dir, "test_predictions.csv"), index=False)
            clean_pred = pred
        if sname == "combined":
            plot_confusion(cm, os.path.join(out_dir, "confusion_matrix_combined_shift.png"),
                           f"{args.model}: field-like 'combined' shift  acc {entry['accuracy']:.3f}  macro-F1 {entry['macro_f1']:.3f}")
            plot_errors(df, probs, os.path.join(out_dir, "errors_combined_shift.png"),
                        f"{args.model}: misclassified under 'combined' shift (clean image shown)")
    print(classification_report(y, clean_pred, target_names=NAMES, digits=4))
    plot_gradcam(model, args.model, df, tf, device, os.path.join(out_dir, "gradcam.png"))
    json.dump(results, open(os.path.join(out_dir, "metrics.json"), "w"), indent=2)
    print("wrote", out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(CONFIGS), required=True)
    main(ap.parse_args())
