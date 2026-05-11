"""
Create Val Split from Train Data
=================================
Moves a percentage of training images into val/ folder.
Run this ONCE before training if you don't have an official val split.

Usage:
    python scripts/create_val_split.py --data_dir data --val_ratio 0.1 --seed 42
"""

import os
import sys
import glob
import shutil
import random
import argparse


def create_val_split(data_dir: str, val_ratio: float = 0.1, seed: int = 42):
    train_pre  = os.path.join(data_dir, "train", "pre-event")
    train_post = os.path.join(data_dir, "train", "post-event")
    train_tgt  = os.path.join(data_dir, "train", "target")

    val_pre    = os.path.join(data_dir, "val", "pre-event")
    val_post   = os.path.join(data_dir, "val", "post-event")
    val_tgt    = os.path.join(data_dir, "val", "target")

    # Create val directories
    for d in [val_pre, val_post, val_tgt]:
        os.makedirs(d, exist_ok=True)

    # Get all training filenames
    all_files = sorted([os.path.basename(f)
                        for f in glob.glob(os.path.join(train_pre, "*.tif"))])

    if not all_files:
        print(f"[Error] No .tif files found in {train_pre}")
        sys.exit(1)

    # Shuffle and select val files
    random.seed(seed)
    random.shuffle(all_files)
    n_val = max(1, int(len(all_files) * val_ratio))
    val_files   = all_files[:n_val]
    train_files = all_files[n_val:]

    print(f"Total images  : {len(all_files)}")
    print(f"Val split     : {n_val} images ({val_ratio*100:.0f}%)")
    print(f"Train remaining: {len(train_files)} images")

    # Move val files
    moved = 0
    for fname in val_files:
        for src_dir, dst_dir in [
            (train_pre,  val_pre),
            (train_post, val_post),
            (train_tgt,  val_tgt),
        ]:
            src = os.path.join(src_dir, fname)
            dst = os.path.join(dst_dir, fname)
            if os.path.exists(src):
                shutil.move(src, dst)
            else:
                print(f"  [Warning] Missing: {src}")
        moved += 1

    print(f"\n[Done] Moved {moved} images to val/")
    print(f"  val/pre-event/  → {len(glob.glob(os.path.join(val_pre,  '*.tif')))} files")
    print(f"  val/post-event/ → {len(glob.glob(os.path.join(val_post, '*.tif')))} files")
    print(f"  val/target/     → {len(glob.glob(os.path.join(val_tgt,  '*.tif')))} files")
    print(f"\n  train/pre-event/ → {len(glob.glob(os.path.join(train_pre, '*.tif')))} files remaining")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",  default="data",  help="Root data directory")
    parser.add_argument("--val_ratio", default=0.1, type=float, help="Fraction for val (default 0.1 = 10%%)")
    parser.add_argument("--seed",      default=42,  type=int,   help="Random seed")
    args = parser.parse_args()
    create_val_split(args.data_dir, args.val_ratio, args.seed)