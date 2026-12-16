"""Train one model.  The loop follows the class labs (run_epoch + history dict).

    python src/train.py --model cnn
    python src/train.py --model resnet18

Saves to results/<model>/: best.pt (best validation macro-F1, ties -> lower val loss), history.json,
curves.png.  The test set is NOT touched here; use evaluate.py afterwards.
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from common import NUM_CLASSES, RESULTS_DIR, get_device, set_seed
from dataset import IMAGENET_MEAN, IMAGENET_STD, make_loaders, train_stats
from models import CONFIGS, count_params


def run_epoch(model, loader, criterion, device, optimizer=None):
    """One pass over a DataLoader. Pass an optimizer to train; omit it to evaluate."""
    train = optimizer is not None
    model.train() if train else model.eval()
    total_loss, preds_all, labels_all = 0.0, [], []
    with (torch.enable_grad() if train else torch.no_grad()):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            if train:
                optimizer.zero_grad()   # 1. clear old gradients
                loss.backward()         # 2. backward
                optimizer.step()        # 3. update weights
            total_loss += loss.item() * labels.size(0)
            preds_all.append(logits.argmax(1).cpu())
            labels_all.append(labels.cpu())
    p, y = torch.cat(preds_all).numpy(), torch.cat(labels_all).numpy()
    return total_loss / len(y), float((p == y).mean()), float(f1_score(y, p, average="macro"))


def get_norm(cfg):
    return (IMAGENET_MEAN, IMAGENET_STD) if cfg["norm"] == "imagenet" else train_stats()


def main(args):
    set_seed(args.seed)
    device = get_device()
    cfg = dict(CONFIGS[args.model])
    if args.epochs:
        cfg["epochs"] = args.epochs
    out_dir = os.path.join(RESULTS_DIR, args.model)
    os.makedirs(out_dir, exist_ok=True)

    mean, std = get_norm(cfg)
    train_loader, val_loader, _ = make_loaders(cfg["img_size"], mean, std, cfg["batch_size"],
                                               num_workers=args.workers)
    model = cfg["build"]().to(device)
    print(f"model={args.model} params={count_params(model):,} device={device} "
          f"train={len(train_loader.dataset)} val={len(val_loader.dataset)}")

    # class-weighted cross-entropy: classes range from 195 (cedar rust) to ~1150 (healthy) train images
    counts = np.bincount(train_loader.dataset.df.label, minlength=NUM_CLASSES)
    weights = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

    history = {k: [] for k in ["train_loss", "train_acc", "train_f1", "val_loss", "val_acc", "val_f1"]}
    best_f1, best_loss, best_epoch, start = -1.0, float("inf"), 0, time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        tr = run_epoch(model, train_loader, criterion, device, optimizer)
        va = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        for k, v in zip(history, tr + va):
            history[k].append(v)
        flag = ""
        # model selection on validation only: highest macro-F1, ties broken by lower val loss
        if va[2] > best_f1 or (va[2] == best_f1 and va[0] < best_loss):
            best_f1, best_loss, best_epoch = va[2], va[0], epoch
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))
            flag = "  *saved"
        print(f"epoch {epoch:2d}/{cfg['epochs']}  train loss {tr[0]:.4f} acc {tr[1]:.4f} | "
              f"val loss {va[0]:.4f} acc {va[1]:.4f} f1 {va[2]:.4f} | {time.time()-start:.0f}s{flag}")

    history.update(best_epoch=best_epoch, best_val_f1=best_f1, train_seconds=time.time() - start,
                   params=count_params(model), seed=args.seed,
                   config={k: v for k, v in cfg.items() if k != "build"})
    json.dump(history, open(os.path.join(out_dir, "history.json"), "w"), indent=2)

    # learning curves (same plot as the demo CNN notebook)
    ep = range(1, cfg["epochs"] + 1)
    plt.figure(figsize=(10, 3.6))
    for i, (key, title) in enumerate([("loss", "Loss"), ("acc", "Accuracy"), ("f1", "Macro-F1")]):
        plt.subplot(1, 3, i + 1)
        plt.plot(ep, history[f"train_{key}"], marker="o", ms=3, label="train")
        plt.plot(ep, history[f"val_{key}"], marker="o", ms=3, label="val")
        plt.axvline(best_epoch, color="gray", ls=":", lw=1)
        plt.xlabel("Epoch"); plt.title(title); plt.legend()
    plt.suptitle(f"{args.model} learning curves (dotted line = selected epoch)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "curves.png"), dpi=150)
    print(f"best val macro-F1 {best_f1:.4f} at epoch {best_epoch}; saved to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(CONFIGS), required=True)
    ap.add_argument("--epochs", type=int, default=0, help="override default epochs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    main(ap.parse_args())
