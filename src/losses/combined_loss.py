"""
Loss Functions for EO-SAR Change Detection
==========================================
Handles severe class imbalance (~200:1 no-change:change ratio).

Strategy: Combined loss = α·BCE + β·Dice + γ·Focal
  - Focal Loss: down-weights easy negatives, focuses on hard positives
  - Dice Loss: directly optimizes overlap (IoU-proxy), immune to class imbalance
  - Weighted BCE: explicit positive class weighting
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Binary Focal Loss for class imbalance.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    alpha: weight for positive (change) class — set high (0.75-0.9) for imbalanced data
    gamma: focusing parameter — higher = more focus on hard examples (2.0 is standard)
    """
    def __init__(self, alpha: float = 0.85, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = torch.exp(-bce)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal = alpha_t * (1 - p_t) ** self.gamma * bce

        if self.reduction == "mean":   return focal.mean()
        if self.reduction == "sum":    return focal.sum()
        return focal


class DiceLoss(nn.Module):
    """
    Soft Dice Loss — directly optimises overlap, robust to class imbalance.
    smooth: prevents division by zero and improves gradient stability
    """
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs   = torch.sigmoid(logits)
        targets = targets.float()
        
        # Flatten spatial dimensions
        probs_f   = probs.view(probs.size(0), -1)
        targets_f = targets.view(targets.size(0), -1)
        
        intersection = (probs_f * targets_f).sum(dim=1)
        dice_score = (2.0 * intersection + self.smooth) / (
            probs_f.sum(dim=1) + targets_f.sum(dim=1) + self.smooth
        )
        return 1.0 - dice_score.mean()


class TverskyLoss(nn.Module):
    """
    Tversky Loss — generalizes Dice with separate FP/FN weights.
    Setting alpha>beta penalizes false negatives more → higher recall.
    Recommended: alpha=0.7, beta=0.3 for change detection (recall > precision).
    """
    def __init__(self, alpha: float = 0.7, beta: float = 0.3, smooth: float = 1.0):
        super().__init__()
        self.alpha = alpha   # weight for FP
        self.beta  = beta    # weight for FN
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs   = torch.sigmoid(logits)
        targets = targets.float()
        
        p_f = probs.view(probs.size(0), -1)
        t_f = targets.view(targets.size(0), -1)
        
        TP = (p_f * t_f).sum(dim=1)
        FP = (p_f * (1 - t_f)).sum(dim=1)
        FN = ((1 - p_f) * t_f).sum(dim=1)
        
        tversky = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        return 1.0 - tversky.mean()


class CombinedLoss(nn.Module):
    """
    Combined loss: weighted BCE + Dice + Focal
    
    Design rationale for EO-SAR change detection:
      - BCE with pos_weight: explicit class weighting (handles ~200:1 imbalance)
      - Dice: region-level loss, not pixel-count-weighted → imbalance-robust
      - Focal: suppresses easy background negatives, focuses on hard change pixels
    """
    def __init__(
        self,
        bce_weight:   float = 0.4,
        dice_weight:  float = 0.4,
        focal_weight: float = 0.2,
        pos_weight:   float = 15.0,
        focal_alpha:  float = 0.85,
        focal_gamma:  float = 2.0,
    ):
        super().__init__()
        self.bce_w   = bce_weight
        self.dice_w  = dice_weight
        self.focal_w = focal_weight

        self.bce   = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(pos_weight)
        )
        self.dice  = DiceLoss()
        self.focal = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> dict:
        # logits: (B, 1, H, W) or (B, H, W)
        # targets: (B, H, W) long tensor
        if logits.dim() == 4:
            logits = logits.squeeze(1)          # (B, H, W)
        targets_f = targets.float()

        # Move pos_weight to correct device
        if self.bce.pos_weight.device != logits.device:
            self.bce.pos_weight = self.bce.pos_weight.to(logits.device)

        l_bce   = self.bce(logits, targets_f)
        l_dice  = self.dice(logits, targets_f)
        l_focal = self.focal(logits, targets_f)

        total = (self.bce_w * l_bce +
                 self.dice_w * l_dice +
                 self.focal_w * l_focal)

        return {
            "loss":       total,
            "loss_bce":   l_bce.detach(),
            "loss_dice":  l_dice.detach(),
            "loss_focal": l_focal.detach(),
        }


def build_loss(cfg: dict) -> CombinedLoss:
    loss_cfg = cfg["training"]["loss"]
    return CombinedLoss(
        bce_weight=loss_cfg.get("bce_weight",   0.4),
        dice_weight=loss_cfg.get("dice_weight",  0.4),
        focal_weight=loss_cfg.get("focal_weight", 0.2),
        pos_weight=loss_cfg.get("pos_weight",   15.0),
        focal_alpha=loss_cfg.get("focal_alpha",  0.85),
        focal_gamma=loss_cfg.get("focal_gamma",  2.0),
    )