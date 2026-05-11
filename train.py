"""
Training Script — GalaxEye EO-SAR Change Detection
===================================================
Usage:
    python train.py --config configs/config.yaml
    python train.py --config configs/config.yaml --resume outputs/checkpoints/last.pth
"""

import os
import sys
import argparse
import random
import time
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
import yaml

# Project imports
sys.path.insert(0, os.path.dirname(__file__))
from src.dataset import build_dataloaders
from src.models.siamese_attn_unet import build_model
from src.losses.combined_loss import build_loss
from src.utils.metrics import ChangeDetectionMetrics, plot_confusion_matrix
from src.utils.visualize import plot_training_curves, plot_prediction_grid


# ── Reproducibility ──────────────────────────────────────────────────────────
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ── Config ────────────────────────────────────────────────────────────────────
def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return cfg


# ── Optimizer & Scheduler ────────────────────────────────────────────────────
def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    opt_cfg = cfg["training"]["optimizer"]
    name = opt_cfg.get("name", "AdamW")
    lr   = float(opt_cfg.get("lr", 3e-4))
    wd   = float(opt_cfg.get("weight_decay", 1e-4))
    
    # Separate encoder (lower lr) and decoder (higher lr) — common practice
    encoder_params = []
    decoder_params = []
    for n, p in model.named_parameters():
        if not p.requires_grad: continue
        if "encoder" in n:
            encoder_params.append(p)
        else:
            decoder_params.append(p)
    
    param_groups = [
        {"params": encoder_params, "lr": lr * 0.1},   # lower LR for pretrained encoder
        {"params": decoder_params, "lr": lr},
    ]
    
    if name == "AdamW":
        betas = tuple(opt_cfg.get("betas", [0.9, 0.999]))
        return torch.optim.AdamW(param_groups, weight_decay=wd, betas=betas)
    elif name == "SGD":
        return torch.optim.SGD(param_groups, weight_decay=wd, momentum=0.9, nesterov=True)
    raise ValueError(f"Unknown optimizer: {name}")


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: dict, n_epochs: int):
    sch_cfg = cfg["training"]["scheduler"]
    name = sch_cfg.get("name", "CosineAnnealingWarmRestarts")
    
    if name == "CosineAnnealingWarmRestarts":
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=sch_cfg.get("T_0", 10),
            T_mult=sch_cfg.get("T_mult", 2),
            eta_min=float(sch_cfg.get("eta_min", 1e-6)),
        )
    elif name == "OneCycleLR":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=[g["lr"] for g in optimizer.param_groups],
            epochs=n_epochs,
            steps_per_epoch=1,
        )
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)


# ── Training Step ─────────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, scaler, device, cfg, epoch):
    model.train()
    metrics = ChangeDetectionMetrics(cfg["evaluation"]["threshold"])
    running = defaultdict(float)
    accum_steps = cfg["training"].get("accumulate_grad_batches", 1)
    use_amp = cfg["training"].get("amp", True) and device.type == "cuda"

    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        eo   = batch["eo"].to(device,  non_blocking=True)
        sar  = batch["sar"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)

        with autocast(enabled=use_amp):
            logits = model(eo, sar)
            loss_dict = criterion(logits, mask)
            loss = loss_dict["loss"] / accum_steps

        scaler.scale(loss).backward()

        if (step + 1) % accum_steps == 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        metrics.update(logits.detach(), mask)
        for k, v in loss_dict.items():
            running[k] += v.item() if hasattr(v, "item") else v

    n = len(loader)
    epoch_metrics = metrics.compute()
    epoch_losses  = {k: v / n for k, v in running.items()}

    return {**epoch_losses, **epoch_metrics}


# ── Validation Step ───────────────────────────────────────────────────────────
@torch.no_grad()
def val_epoch(model, loader, criterion, device, cfg):
    model.eval()
    metrics = ChangeDetectionMetrics(threshold=0.3)
    running = defaultdict(float)
    use_amp = cfg["training"].get("amp", True) and device.type == "cuda"

    # Save one batch for visualisation
    vis_batch, vis_logits = None, None

    for batch in loader:
        eo   = batch["eo"].to(device,  non_blocking=True)
        sar  = batch["sar"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)

        with autocast(enabled=use_amp):
            logits = model(eo, sar)
            loss_dict = criterion(logits, mask)

        metrics.update(logits, mask)
        for k, v in loss_dict.items():
            running[k] += v.item() if hasattr(v, "item") else v

        if vis_batch is None:
            vis_batch  = {k: v.cpu() if isinstance(v, torch.Tensor) else v
                          for k, v in batch.items()}
            vis_logits = logits.cpu()

    n = len(loader)
    epoch_metrics = metrics.compute()
    epoch_losses  = {k: v / n for k, v in running.items()}

    return {**epoch_losses, **epoch_metrics}, metrics.confusion_matrix(), vis_batch, vis_logits


# ── Checkpoint Utilities ──────────────────────────────────────────────────────
def save_checkpoint(state: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)
    print(f"[Ckpt] Saved → {path}")


def load_checkpoint(path: str, model, optimizer=None, scheduler=None):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer and "optimizer" in ckpt: optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler and "scheduler" in ckpt: scheduler.load_state_dict(ckpt["scheduler"])
    print(f"[Ckpt] Loaded from {path} (epoch {ckpt.get('epoch', '?')})")
    return ckpt.get("epoch", 0), ckpt.get("best_metric", 0.0)


# ── Main Training Loop ────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["experiment"]["seed"])

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[Train] Device: {device}")

    # Output directories
    out_dir   = cfg["experiment"]["output_dir"]
    ckpt_dir  = os.path.join(out_dir, "checkpoints")
    pred_dir  = os.path.join(out_dir, "predictions")
    log_dir   = os.path.join(out_dir, "logs")
    for d in [ckpt_dir, pred_dir, log_dir]:
        os.makedirs(d, exist_ok=True)

    # Data
    loaders = build_dataloaders(cfg)

    # Model
    model = build_model(cfg).to(device)

    # Loss, optimizer, scheduler
    criterion = build_loss(cfg).to(device)
    optimizer = build_optimizer(model, cfg)
    n_epochs  = cfg["training"]["epochs"]
    scheduler = build_scheduler(optimizer, cfg, n_epochs)
    scaler    = GradScaler(enabled=cfg["training"].get("amp", True) and device.type == "cuda")

    # Resume
    start_epoch = 0
    best_metric = 0.0
    if args.resume:
        start_epoch, best_metric = load_checkpoint(args.resume, model, optimizer, scheduler)

    # History
    history = defaultdict(list)

    # Early stopping state
    es_cfg      = cfg["training"]["early_stopping"]
    es_patience = es_cfg["patience"]
    es_counter  = 0

    print(f"\n{'='*60}")
    print(f"  Training: {cfg['experiment']['name']}")
    print(f"  Epochs: {n_epochs} | Batch: {cfg['training']['batch_size']}")
    print(f"  Train: {len(loaders['train'].dataset)} patches | "
          f"Val: {len(loaders['val'].dataset)} images")
    print(f"{'='*60}\n")

    for epoch in range(start_epoch, n_epochs):
        t0 = time.time()

        # Train
        train_stats = train_epoch(model, loaders["train"], optimizer, criterion,
                                  scaler, device, cfg, epoch)
        scheduler.step()

        # Validate
        val_stats, cm, vis_batch, vis_logits = val_epoch(
            model, loaders["val"], criterion, device, cfg)

        elapsed = time.time() - t0
        current_metric = val_stats["f1"]

        # Log
        print(f"Ep {epoch+1:03d}/{n_epochs} | "
              f"Loss={train_stats['loss']:.4f} | "
              f"Val F1={val_stats['f1']:.4f} "
              f"IoU={val_stats['iou']:.4f} "
              f"P={val_stats['precision']:.4f} "
              f"R={val_stats['recall']:.4f} | "
              f"{elapsed:.0f}s")

        # Record history
        history["train_loss"].append(train_stats["loss"])
        history["val_loss"].append(val_stats["loss"])
        history["val_f1"].append(val_stats["f1"])
        history["val_iou"].append(val_stats["iou"])
        history["val_precision"].append(val_stats["precision"])
        history["val_recall"].append(val_stats["recall"])

        # Save last checkpoint always
        save_checkpoint({
            "epoch":      epoch + 1,
            "model":      model.state_dict(),
            "optimizer":  optimizer.state_dict(),
            "scheduler":  scheduler.state_dict(),
            "best_metric": best_metric,
            "val_stats":  val_stats,
            "cfg":        cfg,
        }, os.path.join(ckpt_dir, "last.pth"))

        # Save best checkpoint
        if current_metric > best_metric:
            best_metric = current_metric
            es_counter  = 0
            save_checkpoint({
                "epoch":     epoch + 1,
                "model":     model.state_dict(),
                "val_stats": val_stats,
                "cfg":       cfg,
            }, os.path.join(ckpt_dir, "best.pth"))
            print(f"  ✓ New best F1: {best_metric:.4f}")

            # Save confusion matrix for best epoch
            plot_confusion_matrix(cm,
                save_path=os.path.join(pred_dir, "val_confusion_matrix.png"),
                title=f"Validation Confusion Matrix (Epoch {epoch+1})")

            # Save qualitative predictions
            if vis_batch is not None:
                plot_prediction_grid(
                    vis_batch, vis_logits,
                    save_path=os.path.join(pred_dir, f"val_predictions_ep{epoch+1:03d}.png"),
                    n_samples=min(5, vis_batch["eo"].size(0)),
                    threshold=cfg["evaluation"]["threshold"],
                    title_prefix=f"Val Epoch {epoch+1}",
                )
        else:
            es_counter += 1
            if es_counter >= es_patience:
                print(f"\n[EarlyStopping] No improvement for {es_patience} epochs. Stopping.")
                break

    # Final training curves
    plot_training_curves(dict(history),
                         save_path=os.path.join(log_dir, "training_curves.png"))

    # Save history JSON
    with open(os.path.join(log_dir, "history.json"), "w") as f:
        json.dump(dict(history), f, indent=2)

    print(f"\n[Done] Best Val F1: {best_metric:.4f}")
    print(f"[Done] Best checkpoint: {os.path.join(ckpt_dir, 'best.pth')}")


if __name__ == "__main__":
    main()