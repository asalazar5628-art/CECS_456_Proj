"""Dataset + transforms (preprocessing and augmentation)."""
import json
import os

import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from common import ROOT, SPLIT_CSV

# ImageNet statistics: required by the pretrained ResNet-18
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def train_stats():
    s = json.load(open(os.path.join(ROOT, "splits", "split_summary.json")))
    return s["train_mean"], s["train_std"]


def build_transforms(img_size, mean, std, train):
    """Preprocessing for every split; augmentation only for the training split.

    Augmented copies are created on the fly from TRAIN images only, so an
    augmented version of an image can never end up in val/test.
    """
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


class LeafDataset(Dataset):
    def __init__(self, split, transform, csv=SPLIT_CSV):
        df = pd.read_csv(csv)
        self.df = df[df.split == split].reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(os.path.join(ROOT, r.filepath)).convert("RGB")
        return self.transform(img), int(r.label)


def make_loaders(img_size, mean, std, batch_size=32, num_workers=2):
    train_set = LeafDataset("train", build_transforms(img_size, mean, std, train=True))
    val_set = LeafDataset("val", build_transforms(img_size, mean, std, train=False))
    test_set = LeafDataset("test", build_transforms(img_size, mean, std, train=False))
    kw = dict(batch_size=batch_size, num_workers=num_workers)
    return (DataLoader(train_set, shuffle=True, **kw),
            DataLoader(val_set, shuffle=False, **kw),
            DataLoader(test_set, shuffle=False, **kw))
