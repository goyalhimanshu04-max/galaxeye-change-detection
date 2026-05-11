"""
Visualization Utilities for Change Detection
============================================
Prediction overlays, qualitative comparison grids, training curves.
"""

import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from typing import List, Optional


# ── Denormalization ──────────────────────────────────────────────────────────
EO_MEAN  = np.array([87.07, 91.39, 73.39]) / 255.0
EO_STD   = np.array([60.70, 51.33, 48.77]) / 255.0
SAR_MEAN = np.array([44.18]) / 255.0
SAR_STD  = np.array([39.85]) / 255.0

def denorm_eo(t: torch.Tensor) -> np.ndarray:
    """(3,H,W) → (H,W,3) uint8 for display."""
    arr = t.cpu().numpy()
    arr = arr * EO_STD[:, None, None] + EO_MEAN[:, None, None]
    arr = np.clip(arr, 0, 1)
    return np.transpose(arr, (1, 2, 0))

def denorm_sar(t: torch.Tensor) -> np.ndarray:
    """(1,H,W) → (H,W) float [0,1] for display."""
    arr = t.cpu().numpy()[0]
    arr = arr * SAR_STD[0] + SAR_MEAN[0]
    return np.clip(arr, 0, 1)


# ── Colour maps ──────────────────────────────────────────────────────────────
CMAP_CHANGE = ListedColormap(["#1a1a2e", "#FF4136"])   # 0=dark, 1=red

def overlay_mask(image: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Overlay binary mask (H,W) on RGB image (H,W,3). Change pixels shown in red."""
    out = image.copy()
    red_layer = np.zeros_like(image)
    red_layer[mask == 1] = [1.0, 0.1, 0.1]
    out = np.where(mask[:, :, None] == 1,
                   (1 - alpha) * out + alpha * red_layer,
                   out)
    return np.clip(out, 0, 1)


# ── Qualitative Prediction Grid ──────────────────────────────────────────────
def plot_prediction_grid(
    batch: dict,
    pred_logits: torch.Tensor,
    save_path: str,
    n_samples: int = 5,
    threshold: float = 0.5,
    title_prefix: str = "",
):
    """
    Grid of: EO | SAR | Ground Truth | Prediction | Overlay
    for n_samples examples from a batch.
    """
    n = min(n_samples, batch["eo"].size(0))
    probs = torch.sigmoid(pred_logits.squeeze(1)).cpu().numpy()  # (B,H,W)
    preds = (probs >= threshold).astype(np.uint8)
    masks = batch["mask"].cpu().numpy()

    fig, axes = plt.subplots(n, 5, figsize=(20, 4 * n), facecolor="#0f1117")
    if n == 1:
        axes = axes[None, :]

    col_titles = ["EO Pre-event", "SAR Post-event", "Ground Truth", "Prediction", "Overlay (pred)"]
    for col, ct in enumerate(col_titles):
        axes[0, col].set_title(ct, color="white", fontsize=10, fontweight="bold", pad=6)

    for row in range(n):
        eo_disp  = denorm_eo(batch["eo"][row])
        sar_disp = denorm_sar(batch["sar"][row])
        gt       = masks[row]
        pred     = preds[row]
        prob     = probs[row]
        overlay  = overlay_mask(eo_disp, pred)

        # Compute per-sample metrics
        tp = ((pred==1)&(gt==1)).sum()
        fp = ((pred==1)&(gt==0)).sum()
        fn = ((pred==0)&(gt==1)).sum()
        f1 = 2*tp / (2*tp + fp + fn + 1e-7)
        iou = tp / (tp + fp + fn + 1e-7)

        axes[row, 0].imshow(eo_disp)
        axes[row, 1].imshow(sar_disp, cmap="gray")
        axes[row, 2].imshow(gt,   cmap=CMAP_CHANGE, vmin=0, vmax=1)
        axes[row, 3].imshow(prob, cmap="RdYlGn_r",  vmin=0, vmax=1)
        axes[row, 4].imshow(overlay)

        fname = batch.get("fname", [""] * n)
        label = f"{fname[row][:25] if fname else ''}\nF1={f1:.3f} IoU={iou:.3f}"
        axes[row, 0].set_ylabel(label, color="#ccc", fontsize=7.5, rotation=0,
                                labelpad=110, va="center")

        for ax in axes[row]:
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_edgecolor("#333")

    # Legend
    patches = [mpatches.Patch(color="#1a1a2e", label="No-Change"),
               mpatches.Patch(color="#FF4136", label="Change")]
    fig.legend(handles=patches, loc="lower right", ncol=2,
               facecolor="#1a1a2e", labelcolor="white", fontsize=9)

    suptitle = f"{title_prefix} — Qualitative Predictions" if title_prefix else "Qualitative Predictions"
    fig.suptitle(suptitle, color="white", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0.02, 1, 0.97])
    plt.savefig(save_path, dpi=120, bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    print(f"[Viz] Prediction grid saved → {save_path}")


# ── Training Curves ──────────────────────────────────────────────────────────
def plot_training_curves(history: dict, save_path: str):
    """Plot loss and metric curves across epochs."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor="#0f1117")
    colors = {"train": "#4cc9f0", "val": "#f72585"}

    # Loss
    axes[0].set_facecolor("#1a1a2e")
    axes[0].plot(epochs, history["train_loss"], color=colors["train"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"],   color=colors["val"],   label="Val Loss",   linewidth=2)
    axes[0].set_title("Loss", color="white", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch", color="#aaa"); axes[0].set_ylabel("Loss", color="#aaa")
    axes[0].tick_params(colors="#aaa")
    axes[0].legend(facecolor="#0f1117", labelcolor="white")
    for sp in axes[0].spines.values(): sp.set_edgecolor("#333")

    # F1
    axes[1].set_facecolor("#1a1a2e")
    axes[1].plot(epochs, history["val_f1"],  color=colors["val"],   label="Val F1",  linewidth=2)
    axes[1].plot(epochs, history["val_iou"], color="#80ed99",       label="Val IoU", linewidth=2, linestyle="--")
    axes[1].set_title("F1 / IoU", color="white", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch", color="#aaa"); axes[1].set_ylabel("Score", color="#aaa")
    axes[1].tick_params(colors="#aaa")
    axes[1].legend(facecolor="#0f1117", labelcolor="white")
    for sp in axes[1].spines.values(): sp.set_edgecolor("#333")

    # Precision / Recall
    axes[2].set_facecolor("#1a1a2e")
    axes[2].plot(epochs, history["val_precision"], color="#ffd60a", label="Precision", linewidth=2)
    axes[2].plot(epochs, history["val_recall"],    color="#fb8500", label="Recall",    linewidth=2)
    axes[2].set_title("Precision / Recall", color="white", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Epoch", color="#aaa"); axes[2].set_ylabel("Score", color="#aaa")
    axes[2].tick_params(colors="#aaa")
    axes[2].legend(facecolor="#0f1117", labelcolor="white")
    for sp in axes[2].spines.values(): sp.set_edgecolor("#333")

    fig.suptitle("Training Curves", color="white", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    print(f"[Viz] Training curves saved → {save_path}")