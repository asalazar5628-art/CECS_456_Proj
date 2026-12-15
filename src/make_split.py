"""Build a leakage-free train / val / test split of the apple images.

Why this is needed
------------------
PlantVillage photographed each physical leaf several times (different angles /
positions).  A random image-level split puts photos of the *same leaf* in both
train and test, which inflates test accuracy.  We therefore split by LEAF:

* Apple scab and Cedar apple rust: the dataset authors publish the leaf each
  photo belongs to (data/leaf-map.json, from github.com/spMohanty/PlantVillage-Dataset).
  Whole leaves are assigned to one split.
* Black rot: no leaf ids are published.  The photos of one leaf were taken
  back-to-back, so they have consecutive camera frame numbers (true for every
  scab leaf in leaf-map.json).  We sort black-rot photos by frame number, cut
  the sequence into contiguous train / val / test blocks, and DROP a buffer of
  GAP photos at every boundary, so a leaf cannot straddle two splits.
* On top of that, exact duplicates (same MD5) and near duplicates (perceptual
  hash distance <= PHASH_DIST) are merged into the same group across all
  classes, so different versions of the same picture stay in one split.

Output: splits/split.csv (filepath, class, label, group, split) and
        splits/split_summary.json (counts per class and split, train mean/std).

Run:  python src/make_split.py
"""
import argparse
import collections
import hashlib
import json
import os

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from common import CLASSES, CLASS_TO_IDX, DATA_DIR, ROOT, SPLIT_CSV, photo_id, photo_number

FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
PHASH_DIST = 4   # Hamming distance on 64-bit pHash that counts as "same picture"
GAP = 8          # black-rot photos dropped at each split boundary


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def list_images():
    rows = []
    for c in CLASSES:
        for f in sorted(os.listdir(os.path.join(DATA_DIR, c))):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                rows.append({"filepath": f"DATA/{c}/{f}", "class": c,
                             "label": CLASS_TO_IDX[c], "photo_id": photo_id(f),
                             "frame": photo_number(f)})
    return pd.DataFrame(rows)


def main(seed):
    df = list_images()
    leaf_map = json.load(open(os.path.join(ROOT, "data", "leaf-map.json")))

    # 1) starting group = published leaf id, or the photo itself
    groups = []
    for c, pid, frame in zip(df["class"], df["photo_id"], df["frame"]):
        cands = [x for x in leaf_map.get(pid, []) if x.startswith(c)]
        groups.append(cands[0] if cands else f"{c}:::photo_{frame}")
    df["leaf_group"] = groups

    # 2) merge exact and near duplicates into the same group
    print("hashing images for duplicate detection ...")
    md5s, hashes = [], []
    for p in df.filepath:
        b = open(os.path.join(ROOT, p), "rb").read()
        md5s.append(hashlib.md5(b).hexdigest())
        hashes.append(imagehash.phash(Image.open(os.path.join(ROOT, p))).hash.flatten())
    H = np.array(hashes, dtype=np.uint8)
    uf = UnionFind(len(df))
    by_leaf = collections.defaultdict(list)
    for i, g in enumerate(df.leaf_group):
        by_leaf[g].append(i)
    for idx in by_leaf.values():
        for j in idx[1:]:
            uf.union(idx[0], j)
    n_exact = n_near = 0
    by_md5 = collections.defaultdict(list)
    for i, m in enumerate(md5s):
        by_md5[m].append(i)
    for idx in by_md5.values():
        for j in idx[1:]:
            uf.union(idx[0], j); n_exact += 1
    dist = (H[:, None, :] != H[None, :, :]).sum(-1)
    near_pairs = [(i, j) for i, j in zip(*np.where(np.triu(dist <= PHASH_DIST, 1)))]
    for i, j in near_pairs:
        uf.union(int(i), int(j)); n_near += 1
    df["group"] = [f"g{uf.find(i)}" for i in range(len(df))]
    print(f"exact duplicate pairs: {n_exact}, near-duplicate pairs (pHash<={PHASH_DIST}): {n_near}")

    # 3) assign splits
    rng = np.random.default_rng(seed)
    df["split"] = ""
    for c in CLASSES:
        sub = df[df["class"] == c]
        has_leaf_ids = not sub.leaf_group.str.contains(":::photo_").all()
        if has_leaf_ids:
            # shuffle whole groups, then fill train -> val -> test by image count
            g_sizes = sub.groupby("group").size()
            order = rng.permutation(g_sizes.index.values)
            n, filled, cut1, cut2 = len(sub), 0, FRACTIONS["train"], FRACTIONS["train"] + FRACTIONS["val"]
            for g in order:
                frac = filled / n
                s = "train" if frac < cut1 else ("val" if frac < cut2 else "test")
                df.loc[(df["class"] == c) & (df.group == g), "split"] = s
                filled += g_sizes[g]
        else:
            # frame-ordered contiguous blocks with a dropped buffer at boundaries.
            # The frames form separate runs (sessions); split each run the same way.
            sub = sub.sort_values("frame")
            runs, cur = [], [sub.index[0]]
            for prev, nxt in zip(sub.index[:-1], sub.index[1:]):
                if df.at[nxt, "frame"] - df.at[prev, "frame"] > 1:
                    runs.append(cur); cur = []
                cur.append(nxt)
            runs.append(cur)
            for run in runs:
                n = len(run)
                a = int(round(n * FRACTIONS["train"]))
                b = int(round(n * (FRACTIONS["train"] + FRACTIONS["val"])))
                for k, i in enumerate(run):
                    if k < a - GAP // 2:
                        s = "train"
                    elif a + GAP // 2 <= k < b - GAP // 2:
                        s = "val"
                    elif k >= b + GAP // 2:
                        s = "test"
                    else:
                        s = "excluded"   # boundary buffer
                    df.at[i, "split"] = s

    # 4) safety check: a duplicate group must never span two splits
    #    (can only happen through a near-duplicate link into a black-rot block)
    moved = 0
    for g, sub in df[df.split != "excluded"].groupby("group"):
        if sub.split.nunique() > 1:
            keep = sub.split.value_counts().index[0]
            bad = sub.index[sub.split != keep]
            df.loc[bad, "split"] = "excluded"; moved += len(bad)
    print(f"images excluded to resolve cross-split duplicates: {moved}")

    # 5) per-channel mean / std of the TRAIN images (for Normalize, like the MNIST lab)
    px = []
    for p in df[df.split == "train"].filepath:
        px.append(np.asarray(Image.open(os.path.join(ROOT, p)).convert("RGB").resize((64, 64)),
                             dtype=np.float32).reshape(-1, 3) / 255.0)
    px = np.concatenate(px)
    mean = [round(float(v), 4) for v in px.mean(0)]
    std = [round(float(v), 4) for v in px.std(0)]

    os.makedirs(os.path.dirname(SPLIT_CSV), exist_ok=True)
    df[["filepath", "class", "label", "frame", "leaf_group", "group", "split"]].to_csv(SPLIT_CSV, index=False)
    table = pd.crosstab(df["class"], df["split"], margins=True, margins_name="total")
    groups = pd.crosstab(df["class"], df["split"], values=df["group"], aggfunc="nunique")
    summary = {"seed": seed, "fractions": FRACTIONS, "phash_dist": PHASH_DIST, "gap": GAP,
               "exact_duplicate_pairs": n_exact, "near_duplicate_pairs": n_near,
               "images": table.to_dict(), "groups": groups.fillna(0).astype(int).to_dict(),
               "train_mean": mean, "train_std": std}
    json.dump(summary, open(os.path.join(ROOT, "splits", "split_summary.json"), "w"), indent=2)
    print("\nimages per class / split:\n", table)
    print("\ngroups (leaves) per class / split:\n", groups)
    print("\ntrain mean", mean, "std", std)
    print("wrote", SPLIT_CSV)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args().seed)
