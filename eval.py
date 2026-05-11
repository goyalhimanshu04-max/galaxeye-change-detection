"""
Evaluation Script — GalaxEye EO-SAR Change Detection
=====================================================
Evaluates a trained model on val or test split.
Reports IoU, Precision, Recall, F1, confusion matrix,
and saves qualitative prediction visualisations.

Usage:
    python eval.py --data_path /path/to/split --weights outputs/checkpoints/best.pth
    python eval.py --data_path data/test       --weights outputs/checkpoints/best.pth --split test
"""

import os
import sys
import argparse
import json

import numpy as np
import torch
from torch.cuda.amp import autocast
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from src.models.siamese_attn_unet import SiameseAttentionUNet
from src.dataset import EOSARChangeDataset, build_val_transforms
from src.utils.metrics import (ChangeDetectionMetrics, plot_confusion_matrix,
                                find_optimal_threshold)
from src.utils.visualize import plot_prediction_grid
from torch.utils.data import DataLoader


# ── Sliding Window Inference ───────────────────────────────────────────────────
@torch.no_grad()
def sliding_window_predict(
    model: torch.nn.Module,
    eo: torch.Tensor,
    sar: torch.Tensor,
    patch_size: int = 512,
    stride: int = 256,
    device: torch.device = torch.device("cpu"),
    use_tta: bool = False,
) -> torch.Tensor:
    """
    Runs sliding-window inference on a full image.
    Accumulates and averages overlapping patch predictions.
    
    eo:  (1, 3, H, W)
    sar: (1, 1, H, W)
    Returns: (H, W) probability map
    """
    model.eval()
    _, _, H, W = eo.shape
    pred_sum   = torch.zeros(1, 1, H, W, device=device)
    count_map  = torch.zeros(1, 1, H, W, device=device)

    def predict_patch(eo_p, sar_p):
        with autocast(enabled=(device.type == "cuda")):
            logits = model(eo_p.to(device), sar_p.to(device))
        prob = torch.sigmoid(logits)
        if use_tta:
            # Horizontal flip
            logits_hf = model(eo_p.flip(-1).to(device), sar_p.flip(-1).to(device))
            prob = (prob + torch.sigmoid(logits_hf).flip(-1)) / 2
        return prob

    from src.dataset import extract_patches
    coords = extract_patches(H, W, patch_size, stride)

    for r, c in coords:
        eo_patch  = eo[:, :, r:r+patch_size, c:c+patch_size]
        sar_patch = sar[:, :, r:r+patch_size, c:c+patch_size]
        prob_patch = predict_patch(eo_patch, sar_patch).cpu()
        pred_sum[:, :, r:r+patch_size, c:c+patch_size]  += prob_patch
        count_map[:, :, r:r+patch_size, c:c+patch_size] += 1

    return (pred_sum / count_map.clamp(min=1)).squeeze()   # (H, W)


# ── Main Evaluation ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path",   required=True,  help="Path to split directory (contains pre-event/, post-event/, target/)")
    parser.add_argument("--weights",     required=True,  help="Path to model checkpoint (.pth)")
    parser.add_argument("--config",      default=None,   help="Config YAML (auto-loaded from checkpoint if not provided)")
    parser.add_argument("--split",       default="test", choices=["val","test"])
    parser.add_argument("--threshold",   default=None,   type=float, help="Decision threshold (default: from config or auto-search)")
    parser.add_argument("--find_thresh", action="store_true", help="Search for optimal threshold")
    parser.add_argument("--out_dir",     default="outputs/eval", help="Output directory")
    parser.add_argument("--n_vis",       default=10, type=int, help="Number of samples to visualise")
    parser.add_argument("--no_tta",      action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Load checkpoint
    ckpt = torch.load(args.weights, map_location="cpu")
    cfg  = ckpt.get("cfg", None)
    if cfg is None and args.config:
        with open(args.config) as f: cfg = yaml.safe_load(f)
    assert cfg is not None, "Provide --config or ensure checkpoint contains cfg"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Eval] Device: {device} | Split: {args.split}")

    # Override data path so dataset finds files
    # Build a minimal cfg for dataset pointing to data_path directly
    eval_cfg = dict(cfg)
    eval_cfg["data"] = dict(cfg["data"])
    eval_cfg["data"]["root_dir"]    = os.path.dirname(args.data_path)
    eval_cfg["data"][f"{args.split}_dir"] = os.path.basename(args.data_path)

    dataset = EOSARChangeDataset(
        root_dir=eval_cfg["data"]["root_dir"],
        cfg=eval_cfg,
        split=args.split,
        transform=build_val_transforms(),
        patch_based=False,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)
    print(f"[Eval] {len(dataset)} images loaded")

    # Build model
    model = SiameseAttentionUNet(
        encoder_weights=None,
        decoder_channels=cfg["model"].get("decoder_channels", [256,128,64,32,16]),
        use_attention=cfg["model"].get("use_attention", True),
        dropout=0.0,  # no dropout at inference
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    threshold = args.threshold or cfg["evaluation"].get("threshold", 0.5)
    patch_size = cfg["inference"].get("patch_size", 512)
    stride     = cfg["inference"].get("stride", 256)
    use_tta    = (not args.no_tta) and cfg["inference"].get("tta", True)

    # ── Run inference ──────────────────────────────────────────────────────────
    all_logits, all_targets = [], []
    vis_eos, vis_sars, vis_gts, vis_preds = [], [], [], []

    for i, batch in enumerate(loader):
        eo   = batch["eo"]    # (1,3,H,W)
        sar  = batch["sar"]   # (1,1,H,W)
        mask = batch["mask"]  # (1,H,W)

        # Sliding window for full 1024×1024 images
        prob = sliding_window_predict(model, eo, sar, patch_size, stride, device, use_tta)
        # Create pseudo-logit for metrics (logit(p))
        prob_clamp = prob.clamp(1e-6, 1-1e-6)
        logit = torch.log(prob_clamp / (1 - prob_clamp))

        all_logits.append(logit.unsqueeze(0).unsqueeze(0))
        all_targets.append(mask)

        if i < args.n_vis:
            vis_eos.append(eo.squeeze(0))
            vis_sars.append(sar.squeeze(0))
            vis_gts.append(mask.squeeze(0))
            vis_preds.append(logit.unsqueeze(0))

        if (i+1) % 50 == 0:
            print(f"  Processed {i+1}/{len(dataset)}")

    # ── Threshold search (optional) ────────────────────────────────────────────
    if args.find_thresh:
        best = find_optimal_threshold(all_logits, all_targets)
        threshold = best["threshold"]

    # ── Compute metrics ────────────────────────────────────────────────────────
    metrics_obj = ChangeDetectionMetrics(threshold=threshold)
    for logit, target in zip(all_logits, all_targets):
        metrics_obj.update(logit, target)

    results = metrics_obj.compute()
    cm      = metrics_obj.confusion_matrix()

    print(f"\n{'='*50}")
    print(f"  EVALUATION RESULTS — {args.split.upper()}")
    print(f"  Threshold: {threshold:.2f}")
    print(f"{'='*50}")
    print(f"  IoU       : {results['iou']:.4f}")
    print(f"  Precision : {results['precision']:.4f}")
    print(f"  Recall    : {results['recall']:.4f}")
    print(f"  F1 Score  : {results['f1']:.4f}")
    print(f"  Accuracy  : {results['accuracy']:.4f}")
    print(f"{'='*50}")
    print(f"  TP={results['tp']:,} | FP={results['fp']:,} | FN={results['fn']:,} | TN={results['tn']:,}")

    # ── Save outputs ───────────────────────────────────────────────────────────
    results["threshold"] = threshold
    results["split"]     = args.split
    with open(os.path.join(args.out_dir, f"{args.split}_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    plot_confusion_matrix(cm,
        save_path=os.path.join(args.out_dir, f"{args.split}_confusion_matrix.png"),
        title=f"{args.split.capitalize()} Set — Confusion Matrix")

    # Qualitative viz — stack collected samples into batch-like dict
    if vis_eos:
        vis_batch_mock = {
            "eo":   torch.stack(vis_eos),
            "sar":  torch.stack(vis_sars),
            "mask": torch.stack(vis_gts),
            "fname": [dataset.file_names[i] for i in range(len(vis_eos))],
        }
        vis_logit_stack = torch.cat([v.unsqueeze(0) for v in vis_preds], dim=0)
        plot_prediction_grid(
            vis_batch_mock,
            vis_logit_stack,
            save_path=os.path.join(args.out_dir, f"{args.split}_predictions.png"),
            n_samples=min(args.n_vis, len(vis_eos)),
            threshold=threshold,
            title_prefix=f"{args.split.capitalize()} Set",
        )

    print(f"\n[Eval] Results saved → {args.out_dir}")


if __name__ == "__main__":
    main()