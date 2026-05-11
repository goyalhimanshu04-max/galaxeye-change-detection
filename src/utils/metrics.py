"""
Evaluation Metrics for Binary Change Detection
==============================================
Computes IoU, Precision, Recall, F1 for the change class (label=1).
All metrics computed on accumulated predictions across batches.
"""

import numpy as np
import torch
from typing import Dict, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


class ChangeDetectionMetrics:
    """
    Accumulates TP/FP/FN/TN across batches then computes final metrics.
    All metrics are for the Change class (label=1).
    """
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor):
        """
        logits:  (B, 1, H, W) or (B, H, W) — raw model output
        targets: (B, H, W) — binary long tensor
        """
        if logits.dim() == 4:
            logits = logits.squeeze(1)
        preds = (torch.sigmoid(logits) >= self.threshold).long()
        targets = targets.long()

        self.tp += ((preds == 1) & (targets == 1)).sum().item()
        self.fp += ((preds == 1) & (targets == 0)).sum().item()
        self.fn += ((preds == 0) & (targets == 1)).sum().item()
        self.tn += ((preds == 0) & (targets == 0)).sum().item()

    def compute(self) -> Dict[str, float]:
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        eps = 1e-7

        precision = tp / (tp + fp + eps)
        recall    = tp / (tp + fn + eps)
        f1        = 2 * precision * recall / (precision + recall + eps)
        iou       = tp / (tp + fp + fn + eps)
        accuracy  = (tp + tn) / (tp + fp + fn + tn + eps)

        return {
            "iou":       round(iou,       4),
            "precision": round(precision, 4),
            "recall":    round(recall,    4),
            "f1":        round(f1,        4),
            "accuracy":  round(accuracy,  4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }

    def confusion_matrix(self) -> np.ndarray:
        """Returns 2x2 numpy confusion matrix [[TN, FP], [FN, TP]]."""
        return np.array([[self.tn, self.fp],
                         [self.fn, self.tp]])


def plot_confusion_matrix(cm: np.ndarray, save_path: str, title: str = "Confusion Matrix"):
    """Render and save a styled confusion matrix."""
    fig, ax = plt.subplots(figsize=(6, 5), facecolor="#0f1117")
    ax.set_facecolor("#1a1a2e")

    labels = ["No-Change (0)", "Change (1)"]
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-7)

    sns.heatmap(
        cm_norm, annot=False, fmt=".2f", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        ax=ax, linewidths=0.5, linecolor="#333",
        cbar_kws={"shrink": 0.8},
    )

    # Annotate cells with count + percentage
    for i in range(2):
        for j in range(2):
            count = cm[i, j]
            pct   = 100 * cm_norm[i, j]
            color = "white" if cm_norm[i, j] < 0.5 else "#0f1117"
            ax.text(j + 0.5, i + 0.5, f"{count:,}\n({pct:.1f}%)",
                    ha="center", va="center", fontsize=11,
                    color=color, fontweight="bold")

    ax.set_xlabel("Predicted", color="white", fontsize=11)
    ax.set_ylabel("Actual",    color="white", fontsize=11)
    ax.set_title(title,        color="white", fontsize=13, fontweight="bold", pad=12)
    ax.tick_params(colors="white")
    plt.setp(ax.get_xticklabels(), color="white")
    plt.setp(ax.get_yticklabels(), color="white", rotation=0)
    ax.figure.axes[-1].tick_params(colors="white")   # colorbar ticks

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    print(f"[Metrics] Confusion matrix saved → {save_path}")


def find_optimal_threshold(
    logits_list: list,
    targets_list: list,
    thresholds: Optional[list] = None,
) -> Dict:
    """
    Search for threshold that maximises F1 on validation set.
    Returns dict with best threshold and metrics at that threshold.
    """
    if thresholds is None:
        thresholds = [i / 100 for i in range(10, 91, 5)]

    best = {"threshold": 0.5, "f1": 0.0}
    all_logits  = torch.cat(logits_list,  dim=0)
    all_targets = torch.cat(targets_list, dim=0)

    for thr in thresholds:
        m = ChangeDetectionMetrics(threshold=thr)
        m.update(all_logits, all_targets)
        metrics = m.compute()
        if metrics["f1"] > best["f1"]:
            best = {"threshold": thr, **metrics}

    print(f"[Metrics] Optimal threshold: {best['threshold']:.2f} "
          f"→ F1={best['f1']:.4f}, IoU={best['iou']:.4f}, "
          f"P={best['precision']:.4f}, R={best['recall']:.4f}")
    return best