"""Image tables for PAD training and scoring.

Every table has at least: image_id, path, label (1 = bona fide, 0 = attack),
split. Attack rows also carry pai / loo_group; bona fide rows carry the
capture metadata (subject, day, hand, finger, phone, torch, repeat).
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mehndiprint.paths import COLFISPOOF_DIR, EXTERNAL
from mehndiprint.segment import roi_200x100

INPUT_HW = (224, 112)  # ROI 200x100 upsampled to a multiple of 14 (DINOv2) and 32 (CNNs)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_colfispoof(protocol: str = "baseline", root: Path = EXTERNAL,
                    partitions_dir: Path = COLFISPOOF_DIR) -> pd.DataFrame:
    """protocol: baseline | loo_colored_silicone | loo_default_color | loo_printout | loo_transparent"""
    df = pd.read_csv(Path(partitions_dir) / f"colfispoof_{protocol}.csv")
    df = df.rename(columns={"name": "image_id", "LOO_group": "loo_group", "partition": "split"})
    df["path"] = [str(Path(root) / p) for p in df["path"]]
    df["label"] = 0
    df["protocol"] = protocol
    return df


def load_bonafide_manifest(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["label"] = 1
    return df


def read_roi(path: str, roi: bool = True) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    if roi:
        img = roi_200x100(img)
    return img


def to_tensor_array(img_bgr: np.ndarray, hw=INPUT_HW) -> np.ndarray:
    """BGR uint8 -> normalised CHW float32 RGB at `hw`."""
    rgb = cv2.cvtColor(cv2.resize(img_bgr, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return x.transpose(2, 0, 1)


class ImageTable:
    """Minimal torch-style dataset over a table (kept torch-free so CPU tools can use it)."""

    def __init__(self, df: pd.DataFrame, roi: bool = True, augment=None):
        self.df = df.reset_index(drop=True)
        self.roi = roi
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = read_roi(r["path"], self.roi)
        if self.augment is not None:
            img = self.augment(img)
        return to_tensor_array(img), np.float32(r["label"]), i
