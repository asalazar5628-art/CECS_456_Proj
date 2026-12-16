"""Shared settings and helpers used by every script."""
import os
import random
import re

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "DATA")
SPLIT_CSV = os.path.join(ROOT, "splits", "split.csv")
RESULTS_DIR = os.path.join(ROOT, "results")

# The four PlantVillage folders we use (folder name -> short display name)
CLASSES = ["Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy"]
SHORT = {"Apple___Apple_scab": "Scab",
         "Apple___Black_rot": "Black rot",
         "Apple___Cedar_apple_rust": "Cedar rust",
         "Apple___healthy": "Healthy"}
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)


def set_seed(seed=0):
    """Same idea as torch.manual_seed(0) in the labs, but for every library."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    # Same device logic as the class labs: cuda -> mps -> cpu
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def photo_id(filename):
    """'0a1b...___FREC_Scab 3335.JPG' -> 'frec_scab 3335' (key used by leaf-map.json)."""
    stem = filename.split("___")[-1]
    stem = re.sub(r"\.(jpe?g|png)$", "", stem, flags=re.I)
    return stem.split("copy")[0].strip().lower()


def photo_number(filename):
    """Camera frame number at the end of the photo id, e.g. 3335."""
    return int(re.findall(r"(\d+)$", photo_id(filename))[0])
