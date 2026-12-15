"""How much can the class be predicted from the BACKGROUND alone?

Each class in PlantVillage was photographed in its own sessions, so backdrop
colour and framing (how much of the image the leaf fills) differ per class.
A CNN can exploit this shortcut, which would not exist in the field.  We fit a
logistic regression on 4 numbers that describe only the background (mean R, G, B
of non-leaf pixels and the fraction of the image that is background) on TRAIN
and score it on TEST.

    python src/background_bias.py        -> results/background_bias.json
"""
import json
import os

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import CLASSES, RESULTS_DIR, ROOT, SHORT, SPLIT_CSV
from field_shift import leaf_mask


def background_features(path):
    img = Image.open(os.path.join(ROOT, path)).convert("RGB")
    bg = np.asarray(leaf_mask(img)) < 128
    a = np.asarray(img, dtype=np.float32) / 255.0
    rgb = a[bg].mean(0) if bg.sum() > 50 else np.full(3, 0.5)   # leaf fills whole frame
    return [*rgb, bg.mean()]


def main():
    df = pd.read_csv(SPLIT_CSV)
    df = df[df.split.isin(["train", "test"])].reset_index(drop=True)
    X = np.array([background_features(p) for p in df.filepath])
    tr, te = (df.split == "train").values, (df.split == "test").values
    out = {"per_class_mean": {}, "test_accuracy": {}}
    for c in CLASSES:
        m = (df["class"] == c).values
        out["per_class_mean"][SHORT[c]] = {"bg_brightness": round(float(X[m, :3].mean()), 3),
                                           "bg_fraction": round(float(X[m, 3].mean()), 3)}
    for name, cols in [("bg colour", [0, 1, 2]), ("bg fraction", [3]), ("bg colour + fraction", [0, 1, 2, 3])]:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        clf.fit(X[tr][:, cols], df.label[tr])
        out["test_accuracy"][name] = round(float(clf.score(X[te][:, cols], df.label[te])), 4)
    out["majority_class_baseline"] = round(float(np.bincount(df.label[te]).max() / te.sum()), 4)
    json.dump(out, open(os.path.join(RESULTS_DIR, "background_bias.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
