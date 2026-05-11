"""
Data Exploration Script — GalaxEye EO-SAR Dataset
==================================================
Run this BEFORE any training. Generates:
  - Dataset statistics (class distribution, channel stats)
  - Sample visualisations (EO/SAR pairs + masks)
  - Patch coverage analysis
  - Per-event change ratio analysis

Usage:
    python scripts/explore_data.py --data_dir data/train --out_dir outputs/eda
"""

import os
import sys
import argparse
import glob
import json

import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.dataset import remap_labels


def explore(data_dir: str, out_dir: str, max_files: int = None):
    os.makedirs(out_dir, exist_ok=True)

    pre_files  = sorted(glob.glob(os.path.join(data_dir, "pre-event",  "*.tif")))
    post_files = sorted(glob.glob(os.path.join(data_dir, "post-event", "*.tif")))
    tgt_files  = sorted(glob.glob(os.path.join(data_dir, "target",     "*.tif")))

    if max_files:
        pre_files  = pre_files[:max_files]
        post_files = post_files[:max_files]
        tgt_files  = tgt_files[:max_files]

    print(f"Files — pre: {len(pre_files)}, post: {len(post_files)}, target: {len(tgt_files)}")

    # ── 1. File Consistency Check ────────────────────────────────────────────
    pre_names  = {os.path.basename(f) for f in pre_files}
    post_names = {os.path.basename(f) for f in post_files}
    tgt_names  = {os.path.basename(f) for f in tgt_files}
    consistent = pre_names == post_names == tgt_names
    print(f"[Check] Filenames consistent across splits: {consistent}")
    if not consistent:
        missing = pre_names.symmetric_difference(post_names.union(tgt_names))
        print(f"  Mismatched files: {missing}")

    # ── 2. Per-file Statistics ────────────────────────────────────────────────
    stats = []
    class_totals = {0: 0, 1: 0, 2: 0, 3: 0}
    eo_means_all, sar_means_all = [], []
    shapes = {}

    for pre_f, post_f, tgt_f in zip(pre_files, post_files, tgt_files):
        with rasterio.open(pre_f) as s:
            eo  = s.read().astype(np.float32)
            eo_shape = eo.shape
            eo_nodata = s.nodata
        with rasterio.open(post_f) as s:
            sar = s.read().astype(np.float32)
            sar_shape = sar.shape
        with rasterio.open(tgt_f) as s:
            tgt_orig = s.read(1).astype(np.uint8)

        tgt_bin = remap_labels(tgt_orig)
        for v in [0,1,2,3]:
            class_totals[v] += (tgt_orig == v).sum()

        change_frac = tgt_bin.mean()
        eo_means_all.append(eo.mean(axis=(1,2)))
        sar_means_all.append(sar.mean())
        shapes[eo_shape] = shapes.get(eo_shape, 0) + 1

        stats.append({
            "file":         os.path.basename(pre_f),
            "eo_shape":     str(eo_shape),
            "sar_shape":    str(sar_shape),
            "change_frac":  float(change_frac),
            "eo_mean":      eo.mean(axis=(1,2)).tolist(),
            "sar_mean":     float(sar.mean()),
            "nodata":       eo_nodata,
        })

    total_px = sum(class_totals.values())
    no_change = class_totals[0] + class_totals[1]
    change    = class_totals[2] + class_totals[3]
    imbalance = no_change / max(change, 1)

    summary = {
        "n_files":          len(pre_files),
        "class_counts":     {k: int(v) for k,v in class_totals.items()},
        "binary_no_change": int(no_change),
        "binary_change":    int(change),
        "change_fraction":  round(change / total_px * 100, 4),
        "imbalance_ratio":  round(imbalance, 1),
        "eo_shapes":        {str(k): v for k, v in shapes.items()},
        "eo_channel_mean":  np.array(eo_means_all).mean(axis=0).round(3).tolist(),
        "eo_channel_std":   np.array(eo_means_all).std(axis=0).round(3).tolist(),
        "sar_mean":         round(float(np.mean(sar_means_all)), 3),
        "sar_std":          round(float(np.std(sar_means_all)),  3),
    }

    with open(os.path.join(out_dir, "dataset_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n[Summary]")
    print(f"  Change pixels: {change:,} / {total_px:,} = {summary['change_fraction']:.3f}%")
    print(f"  Imbalance:     {imbalance:.1f}:1 (no-change:change)")
    print(f"  EO mean (RGB): {summary['eo_channel_mean']}")
    print(f"  SAR mean:      {summary['sar_mean']} ± {summary['sar_std']}")
    print(f"  Image shapes:  {shapes}")

    # ── 3. Distribution Plots ─────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor="#0f1117")

    # Class pie
    ax = axes[0]
    ax.set_facecolor("#0f1117")
    names  = ["Background\n(→No-Chg)", "Intact\n(→No-Chg)", "Damaged\n(→Chg)", "Destroyed\n(→Chg)"]
    colors = ["#264653", "#2a9d8f", "#e9c46a", "#e76f51"]
    vals   = [class_totals[i] for i in range(4)]
    ax.pie(vals, labels=names, colors=colors, autopct="%1.2f%%",
           textprops={"color":"white","fontsize":8}, startangle=90, pctdistance=0.75)
    ax.set_title("Original 4-Class Distribution", color="white", fontweight="bold", fontsize=11)

    # Change % histogram
    ax = axes[1]
    ax.set_facecolor("#1a1a2e")
    change_pcts = [s["change_frac"]*100 for s in stats]
    ax.hist(change_pcts, bins=30, color="#e76f51", edgecolor="#c1121f", alpha=0.85)
    ax.axvline(np.mean(change_pcts), color="#ffd60a", linewidth=2, linestyle="--",
               label=f"Mean={np.mean(change_pcts):.2f}%")
    ax.set_xlabel("Change Pixel %", color="#aaa")
    ax.set_ylabel("# Images", color="#aaa")
    ax.set_title("Change Pixel % per Image", color="white", fontweight="bold", fontsize=11)
    ax.tick_params(colors="#aaa")
    ax.legend(facecolor="#0f1117", labelcolor="white")
    for sp in ax.spines.values(): sp.set_edgecolor("#333")

    # EO/SAR means scatter
    ax = axes[2]
    ax.set_facecolor("#1a1a2e")
    eo_r = [s["eo_mean"][0] for s in stats]
    ax.scatter(eo_r, [s["sar_mean"] for s in stats],
               c=[s["change_frac"] for s in stats],
               cmap="YlOrRd", alpha=0.7, s=30, edgecolors="none")
    ax.set_xlabel("EO Red-channel Mean", color="#aaa")
    ax.set_ylabel("SAR Mean", color="#aaa")
    ax.set_title("EO vs SAR Mean (colour=change%)", color="white", fontweight="bold", fontsize=11)
    ax.tick_params(colors="#aaa")
    for sp in ax.spines.values(): sp.set_edgecolor("#333")

    fig.suptitle("Dataset Distribution Analysis", color="white", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "distribution_analysis.png"), dpi=130,
                bbox_inches="tight", facecolor="#0f1117")
    plt.close()

    # ── 4. Sample Visualisations (top-5 by change ratio) ──────────────────────
    stats_sorted = sorted(stats, key=lambda s: s["change_frac"], reverse=True)
    top_samples  = [s["file"] for s in stats_sorted[:5]]

    fig, axes = plt.subplots(5, 4, figsize=(18, 22), facecolor="#0f1117")
    col_titles = ["EO Pre-event (RGB)", "SAR Post-event", "Original Labels", "Binary Mask"]
    for col, ct in enumerate(col_titles):
        axes[0, col].set_title(ct, color="white", fontsize=11, fontweight="bold", pad=8)

    cmap4 = ListedColormap(["#264653","#2a9d8f","#e9c46a","#e76f51"])
    cmap2 = ListedColormap(["#1a1a2e","#FF4136"])

    for row, fname in enumerate(top_samples):
        pre_f  = os.path.join(data_dir, "pre-event",  fname)
        post_f = os.path.join(data_dir, "post-event", fname)
        tgt_f  = os.path.join(data_dir, "target",     fname)
        with rasterio.open(pre_f) as s:  eo  = s.read().astype(np.float32)
        with rasterio.open(post_f) as s: sar = s.read(1).astype(np.float32)
        with rasterio.open(tgt_f) as s:  tgt = s.read(1).astype(np.uint8)

        eo_disp = np.transpose(eo, (1,2,0)) / 255.0
        eo_disp = np.clip(eo_disp / np.percentile(eo_disp, 98), 0, 1)
        sar_n   = np.clip(sar / (np.percentile(sar, 98)+1e-6), 0, 1)
        tgt_bin = remap_labels(tgt)

        axes[row, 0].imshow(eo_disp)
        axes[row, 1].imshow(sar_n, cmap="gray")
        axes[row, 2].imshow(tgt, cmap=cmap4, vmin=0, vmax=3)
        axes[row, 3].imshow(tgt_bin, cmap=cmap2, vmin=0, vmax=1)

        for col in range(4):
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
            for sp in axes[row, col].spines.values(): sp.set_edgecolor("#333")

        axes[row, 0].set_ylabel(
            f"{fname[:30]}\nChange: {100*tgt_bin.mean():.2f}%",
            color="#ccc", fontsize=8, rotation=0, labelpad=120, va="center")

    patches4 = [mpatches.Patch(color=c, label=l) for c,l in zip(
        ["#264653","#2a9d8f","#e9c46a","#e76f51"],
        ["Background(0)","Intact(1)","Damaged(2)","Destroyed(3)"])]
    axes[4,2].legend(handles=patches4, loc="lower center", bbox_to_anchor=(0.5,-0.35),
                     ncol=2, fontsize=7, facecolor="#1a1a2e", labelcolor="white")

    fig.suptitle("Top-5 Samples by Change Ratio", color="white", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0,0,1,0.97])
    plt.savefig(os.path.join(out_dir, "sample_visualisations.png"), dpi=120,
                bbox_inches="tight", facecolor="#0f1117")
    plt.close()

    print(f"\n[EDA] All outputs saved → {out_dir}")
    print(f"  - dataset_summary.json")
    print(f"  - distribution_analysis.png")
    print(f"  - sample_visualisations.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/train", help="Train split directory")
    parser.add_argument("--out_dir",  default="outputs/eda", help="Where to save EDA outputs")
    parser.add_argument("--max_files", default=None, type=int, help="Limit files analysed (for speed)")
    args = parser.parse_args()
    explore(args.data_dir, args.out_dir, args.max_files)