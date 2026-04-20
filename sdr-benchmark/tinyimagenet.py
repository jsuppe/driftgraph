"""
Tiny-ImageNet loader
====================
200 classes, 500 train + 50 val images per class, 64x64 RGB.

Downloads and extracts from Stanford (the canonical host) on first call.
Returns numpy arrays in the same (N, H, W, 3) uint8 format as CIFAR-100
so the existing feature-extractor pipeline works unchanged.

Usage:
    from tinyimagenet import load_tinyimagenet
    X_train, y_train, X_test, y_test = load_tinyimagenet()
"""

import os
import sys
import zipfile
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

TINY_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
TINY_ZIP = "data/tiny-imagenet-200.zip"
TINY_DIR = "data/tiny-imagenet-200"
CACHE    = "data/tinyimagenet_arrays.npz"


def _download(url: str, dest: str):
    """Streaming download. Raises on failure — no silent retry."""
    import urllib.request
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    if Path(dest).exists():
        return
    print(f"  Downloading {url} → {dest} (~240 MB)...", flush=True)
    urllib.request.urlretrieve(url, dest)


def _extract(zip_path: str, out_dir: str):
    if Path(out_dir).exists():
        return
    print(f"  Extracting {zip_path}...", flush=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(Path(out_dir).parent)


def _load_images(root: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Read all train + val images into uint8 HWC arrays.
    Returns (X_train, y_train, X_test, y_test, class_ids) where class_ids
    is the sorted list of wnids that defines the integer label mapping.
    """
    from PIL import Image

    train_dir = root / "train"
    val_dir = root / "val"

    # Class list = sorted wnids (200 entries). Label = index into this list.
    class_ids = sorted([p.name for p in train_dir.iterdir() if p.is_dir()])
    wnid_to_idx = {w: i for i, w in enumerate(class_ids)}
    assert len(class_ids) == 200, f"Expected 200 classes, got {len(class_ids)}"

    # ── Train ──
    X_train_list, y_train_list = [], []
    for wnid in class_ids:
        img_dir = train_dir / wnid / "images"
        for img_path in sorted(img_dir.iterdir()):
            img = Image.open(img_path).convert("RGB")
            X_train_list.append(np.array(img, dtype=np.uint8))
            y_train_list.append(wnid_to_idx[wnid])
    X_train = np.stack(X_train_list)
    y_train = np.array(y_train_list, dtype=np.int64)

    # ── Val (used as test since Tiny-ImageNet test set has no public labels) ──
    # val/val_annotations.txt has columns: filename, wnid, bbox...
    val_ann = val_dir / "val_annotations.txt"
    filename_to_wnid = {}
    with open(val_ann) as f:
        for line in f:
            parts = line.strip().split("\t")
            filename_to_wnid[parts[0]] = parts[1]

    X_test_list, y_test_list = [], []
    val_imgs = val_dir / "images"
    for fname in sorted(filename_to_wnid):
        img = Image.open(val_imgs / fname).convert("RGB")
        X_test_list.append(np.array(img, dtype=np.uint8))
        y_test_list.append(wnid_to_idx[filename_to_wnid[fname]])
    X_test = np.stack(X_test_list)
    y_test = np.array(y_test_list, dtype=np.int64)

    return X_train, y_train, X_test, y_test, class_ids


def load_tinyimagenet(force_redownload: bool = False
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (X_train, y_train, X_test, y_test) matching CIFAR-100 format:
      X_* : uint8 (N, 64, 64, 3)
      y_* : int64 (N,), labels in [0, 200)

    Cached to data/tinyimagenet_arrays.npz after first load (~3 GB decoded).
    """
    cache = Path(CACHE)
    if cache.exists() and not force_redownload:
        print(f"  Loading cached Tiny-ImageNet from {cache}", flush=True)
        data = np.load(cache)
        return data["X_train"], data["y_train"], data["X_test"], data["y_test"]

    _download(TINY_URL, TINY_ZIP)
    _extract(TINY_ZIP, TINY_DIR)
    root = Path(TINY_DIR)

    print(f"  Reading images from {root}...", flush=True)
    X_train, y_train, X_test, y_test, _ = _load_images(root)
    print(f"  Train: {X_train.shape}  Test: {X_test.shape}", flush=True)

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache,
                        X_train=X_train, y_train=y_train,
                        X_test=X_test, y_test=y_test)
    print(f"  Cached to {cache}", flush=True)
    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    # Sanity check: download, load, print shapes + class distribution
    X_tr, y_tr, X_te, y_te = load_tinyimagenet()
    print(f"\nTrain: {X_tr.shape} {X_tr.dtype}  labels {y_tr.min()}..{y_tr.max()}")
    print(f"Test : {X_te.shape} {X_te.dtype}  labels {y_te.min()}..{y_te.max()}")
    print(f"Classes: {len(np.unique(y_tr))}")
    _, counts = np.unique(y_tr, return_counts=True)
    print(f"Train samples/class: min={counts.min()} max={counts.max()} mean={counts.mean():.0f}")
