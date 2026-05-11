"""
Diagnostic Script — Check Model Output Probabilities
=====================================================
Run this to understand why F1=0.
Loads the saved checkpoint and checks what probability values
the model is actually outputting on val data.

Usage:
    python scripts/check_predictions.py
"""

import os
import sys
import glob
import torch
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.dataset import EOSARChangeDataset, build_val_transforms
from src.models.siamese_attn_unet import SiameseAttentionUNet
from torch.utils.data import DataLoader


def check(cfg_path="configs/config.yaml", ckpt_path="outputs/checkpoints/last.pth"):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cpu")

    # Load val dataset
    val_ds = EOSARChangeDataset(
        cfg["data"]["root_dir"], cfg, "val",
        build_val_transforms(), patch_based=False
    )
    loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    # Load model
    model = SiameseAttentionUNet(
        encoder_weights=None,
        decoder_channels=cfg["model"].get("decoder_channels", [128, 64, 32, 16, 8]),
        use_attention=cfg["model"].get("use_attention", True),
        dropout=0.0,
    )

    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        print(f"Loaded checkpoint: {ckpt_path}")
    else:
        print("No checkpoint found — using random weights")

    model.eval()

    all_probs = []
    all_masks = []

    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= 5:  # check first 5 images only
                break
            eo   = batch["eo"]
            sar  = batch["sar"]
            mask = batch["mask"]

            # Use small patches for speed
            eo_p  = eo[:, :, :256, :256]
            sar_p = sar[:, :, :256, :256]
            msk_p = mask[:, :256, :256]

            logits = model(eo_p, sar_p)
            probs  = torch.sigmoid(logits.squeeze())

            all_probs.append(probs.numpy().flatten())
            all_masks.append(msk_p.numpy().flatten())

            change_px    = (msk_p == 1).sum().item()
            nochange_px  = (msk_p == 0).sum().item()
            max_prob     = probs.max().item()
            mean_prob    = probs.mean().item()
            prob_at_change = probs.numpy()[msk_p.numpy()[0] == 1] if change_px > 0 else np.array([0])

            print(f"\nImage {i+1}: {batch['fname'][0]}")
            print(f"  Change pixels    : {change_px} ({100*change_px/(change_px+nochange_px):.3f}%)")
            print(f"  Max probability  : {max_prob:.4f}")
            print(f"  Mean probability : {mean_prob:.4f}")
            print(f"  Prob at change px: mean={prob_at_change.mean():.4f} max={prob_at_change.max():.4f}" if change_px > 0 else "  No change pixels in this patch")

    all_probs = np.concatenate(all_probs)
    all_masks = np.concatenate(all_masks)

    print("\n" + "="*50)
    print("OVERALL PROBABILITY DISTRIBUTION")
    print("="*50)
    print(f"  Min prob  : {all_probs.min():.4f}")
    print(f"  Max prob  : {all_probs.max():.4f}")
    print(f"  Mean prob : {all_probs.mean():.4f}")
    print(f"  Median    : {np.median(all_probs):.4f}")
    print(f"  % above 0.5 threshold : {100*(all_probs > 0.5).mean():.3f}%")
    print(f"  % above 0.3 threshold : {100*(all_probs > 0.3).mean():.3f}%")
    print(f"  % above 0.1 threshold : {100*(all_probs > 0.1).mean():.3f}%")

    print("\nTHRESHOLD SEARCH — F1 at different thresholds:")
    print("-"*40)
    for thr in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
        preds = (all_probs >= thr).astype(int)
        tp = ((preds == 1) & (all_masks == 1)).sum()
        fp = ((preds == 1) & (all_masks == 0)).sum()
        fn = ((preds == 0) & (all_masks == 1)).sum()
        p  = tp / (tp + fp + 1e-7)
        r  = tp / (tp + fn + 1e-7)
        f1 = 2 * p * r / (p + r + 1e-7)
        iou = tp / (tp + fp + fn + 1e-7)
        print(f"  thr={thr:.2f} | P={p:.3f} R={r:.3f} F1={f1:.3f} IoU={iou:.3f} | predicted_change={100*preds.mean():.2f}%")

    print("\nCONCLUSION:")
    if all_probs.max() < 0.1:
        print("  ⚠ Model outputs very low probs everywhere — imbalance collapse")
        print("  → Increase pos_weight to 100, focal_alpha to 0.99, train more epochs")
    elif all_probs.max() < 0.3:
        print("  ⚠ Model is uncertain — lower threshold to 0.1 or 0.15")
        print("  → Try threshold=0.1 in config and retrain with more epochs")
    else:
        print("  ✓ Model has reasonable probability range")
        print("  → Just lower the threshold in config.yaml evaluation.threshold")


if __name__ == "__main__":
    check()