"""
Local Test Suite — Run before going to Colab
=============================================
Runs 6 checks in sequence. All must pass before Colab.

Usage:
    python scripts/local_test.py
"""

import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

PASS = "  [PASS]"
FAIL = "  [FAIL]"
SEP  = "=" * 55


def section(title):
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)


def run_test(name, fn):
    try:
        fn()
        print(f"{PASS} {name}")
        return True
    except Exception as e:
        print(f"{FAIL} {name}")
        print(f"         Error: {e}")
        traceback.print_exc()
        return False


# ── Test 1 — Imports ──────────────────────────────────────────
def test_imports():
    section("TEST 1 — Imports")
    results = []

    def t_dataset():
        from src.dataset import (EOSARChangeDataset, build_dataloaders,
                                  remap_labels, extract_patches,
                                  build_train_transforms, build_val_transforms)
    def t_model():
        from src.models.siamese_attn_unet import (SiameseAttentionUNet,
                                                   build_model)
    def t_loss():
        from src.losses.combined_loss import (CombinedLoss, DiceLoss,
                                               FocalLoss, build_loss)
    def t_metrics():
        from src.utils.metrics import (ChangeDetectionMetrics,
                                        plot_confusion_matrix,
                                        find_optimal_threshold)
    def t_viz():
        from src.utils.visualize import (plot_prediction_grid,
                                          plot_training_curves)

    for name, fn in [
        ("src.dataset",                t_dataset),
        ("src.models.siamese_attn_unet", t_model),
        ("src.losses.combined_loss",   t_loss),
        ("src.utils.metrics",          t_metrics),
        ("src.utils.visualize",        t_viz),
    ]:
        results.append(run_test(name, fn))
    return all(results)


# ── Test 2 — Label Remapping ──────────────────────────────────
def test_label_remap():
    section("TEST 2 — Label Remapping")
    import numpy as np
    from src.dataset import remap_labels

    mask = np.array([[0, 1, 2, 3]], dtype=np.uint8)
    out  = remap_labels(mask)
    assert out[0, 0] == 0, f"Background should be 0, got {out[0,0]}"
    assert out[0, 1] == 0, f"Intact should be 0, got {out[0,1]}"
    assert out[0, 2] == 1, f"Damaged should be 1, got {out[0,2]}"
    assert out[0, 3] == 1, f"Destroyed should be 1, got {out[0,3]}"
    print(f"  Input  : {mask}")
    print(f"  Output : {out}")
    print(f"  Remapping: Background(0)→0 ✓ Intact(1)→0 ✓ "
          f"Damaged(2)→1 ✓ Destroyed(3)→1 ✓")


# ── Test 3 — Dataset Loading ──────────────────────────────────
def test_dataset():
    section("TEST 3 — Dataset Loading")
    import yaml
    import torch
    from src.dataset import build_dataloaders

    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    loaders = build_dataloaders(cfg, use_weighted_sampler=False)

    # Check train batch
    batch = next(iter(loaders["train"]))
    eo    = batch["eo"]
    sar   = batch["sar"]
    mask  = batch["mask"]

    print(f"  EO shape       : {eo.shape}   (expect [B,3,H,W])")
    print(f"  SAR shape      : {sar.shape}  (expect [B,1,H,W])")
    print(f"  Mask shape     : {mask.shape} (expect [B,H,W])")
    print(f"  EO dtype       : {eo.dtype}   (expect float32)")
    print(f"  Mask dtype     : {mask.dtype} (expect int64/long)")
    print(f"  Mask values    : {mask.unique().tolist()} (expect [0] or [0,1])")
    print(f"  EO value range : {eo.min():.2f} to {eo.max():.2f}")
    print(f"  SAR value range: {sar.min():.2f} to {sar.max():.2f}")

    assert eo.shape[1]   == 3,    f"EO must have 3 channels, got {eo.shape[1]}"
    assert sar.shape[1]  == 1,    f"SAR must have 1 channel, got {sar.shape[1]}"
    assert eo.dtype      == torch.float32, "EO must be float32"
    assert mask.dtype    == torch.int64,   "Mask must be int64"
    assert set(mask.unique().tolist()).issubset({0, 1}), \
        f"Mask must contain only 0/1, got {mask.unique().tolist()}"
    assert eo.shape[2]   == sar.shape[2],  "EO and SAR height must match"
    assert eo.shape[3]   == sar.shape[3],  "EO and SAR width must match"


# ── Test 4 — Model Forward Pass ───────────────────────────────
def test_model():
    section("TEST 4 — Model Forward Pass")
    import torch
    import yaml
    from src.models.siamese_attn_unet import build_model

    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    model = build_model(cfg)
    model.eval()

    B, H, W = 2, 256, 256
    eo  = torch.randn(B, 3, H, W)
    sar = torch.randn(B, 1, H, W)

    t0 = time.time()
    with torch.no_grad():
        out = model(eo, sar)
    elapsed = time.time() - t0

    print(f"  Input EO     : {eo.shape}")
    print(f"  Input SAR    : {sar.shape}")
    print(f"  Output shape : {out.shape}  (expect [B,1,H,W])")
    print(f"  Output range : {out.min().item():.3f} to {out.max().item():.3f}")
    print(f"  Forward time : {elapsed:.2f}s (CPU)")

    assert out.shape == (B, 1, H, W), \
        f"Output shape mismatch: expected {(B,1,H,W)}, got {out.shape}"
    assert not torch.isnan(out).any(),  "NaN in model output"
    assert not torch.isinf(out).any(),  "Inf in model output"


# ── Test 5 — Loss Function ────────────────────────────────────
def test_loss():
    section("TEST 5 — Loss Function")
    import torch
    import yaml
    from src.losses.combined_loss import build_loss

    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    criterion = build_loss(cfg)
    logits  = torch.randn(2, 1, 256, 256)
    targets = torch.randint(0, 2, (2, 256, 256))

    loss_dict = criterion(logits, targets)

    print(f"  Total loss  : {loss_dict['loss'].item():.4f}")
    print(f"  BCE loss    : {loss_dict['loss_bce'].item():.4f}")
    print(f"  Dice loss   : {loss_dict['loss_dice'].item():.4f}")
    print(f"  Focal loss  : {loss_dict['loss_focal'].item():.4f}")

    assert loss_dict["loss"].item() > 0,    "Loss must be positive"
    assert not torch.isnan(loss_dict["loss"]), "NaN in loss"

    # Test backward pass
    loss_dict["loss"].backward()
    print(f"  Backward pass: OK")


# ── Test 6 — Metrics ─────────────────────────────────────────
def test_metrics():
    section("TEST 6 — Metrics")
    import torch
    from src.utils.metrics import ChangeDetectionMetrics

    m = ChangeDetectionMetrics(threshold=0.5)

    # Perfect prediction
    logits  = torch.tensor([[[[5.0, -5.0], [-5.0, 5.0]]]])   # (1,1,2,2)
    targets = torch.tensor([[[1, 0], [0, 1]]])                # (1,2,2)
    m.update(logits, targets)
    r = m.compute()
    print(f"  Perfect pred  — F1={r['f1']:.3f} IoU={r['iou']:.3f} "
          f"P={r['precision']:.3f} R={r['recall']:.3f}")
    assert r["f1"]  == 1.0, f"Perfect pred F1 should be 1.0, got {r['f1']}"
    assert r["iou"] == 1.0, f"Perfect pred IoU should be 1.0, got {r['iou']}"

    # All-wrong prediction
    m.reset()
    logits  = torch.tensor([[[[-5.0, 5.0], [5.0, -5.0]]]])
    targets = torch.tensor([[[1, 0], [0, 1]]])
    m.update(logits, targets)
    r2 = m.compute()
    print(f"  All-wrong pred — F1={r2['f1']:.3f} IoU={r2['iou']:.3f}")
    assert r2["f1"] < 0.01, f"All-wrong F1 should be ~0, got {r2['f1']}"

    print(f"  Metrics logic: OK")


# ── Test 7 — 2-Epoch Training ─────────────────────────────────
def test_training():
    section("TEST 7 — End-to-End 2-Epoch Training")
    import subprocess
    print("  Running: python train.py --config configs/config.yaml")
    print("  (This takes ~5-10 minutes on CPU)\n")
    result = subprocess.run(
        [sys.executable, "train.py", "--config", "configs/config.yaml"],
        capture_output=False,
        text=True,
    )
    assert result.returncode == 0, \
        f"Training failed with return code {result.returncode}"
    import os
    assert os.path.exists("outputs/checkpoints/last.pth"), \
        "last.pth not created after training"
    print("\n  Training completed successfully")
    print("  Checkpoint saved: outputs/checkpoints/last.pth")


# ── Test 8 — Eval Script ──────────────────────────────────────
def test_eval():
    section("TEST 8 — Evaluation Script")
    import subprocess
    print("  Running eval.py on val set...")
    result = subprocess.run(
        [sys.executable, "eval.py",
         "--data_path", "data/val",
         "--weights",   "outputs/checkpoints/best.pth",
         "--split",     "val",
         "--no_tta"],
        capture_output=False,
        text=True,
    )
    assert result.returncode == 0, \
        f"Eval failed with return code {result.returncode}"
    import os
    assert os.path.exists("outputs/eval/val_metrics.json"), \
        "val_metrics.json not created"
    assert os.path.exists("outputs/eval/val_confusion_matrix.png"), \
        "val_confusion_matrix.png not created"
    print("  Eval completed successfully")
    print("  Metrics saved: outputs/eval/val_metrics.json")

    import json
    with open("outputs/eval/val_metrics.json") as f:
        m = json.load(f)
    print(f"  Val IoU: {m['iou']:.4f} | F1: {m['f1']:.4f} | "
          f"P: {m['precision']:.4f} | R: {m['recall']:.4f}")


# ── Main ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*55)
    print("  GALAXEYE LOCAL TEST SUITE")
    print("  Run all 8 tests before going to Colab")
    print("="*55)

    tests = [
        ("Imports",           test_imports),
        ("Label Remapping",   test_label_remap),
        ("Dataset Loading",   test_dataset),
        ("Model Forward Pass",test_model),
        ("Loss Function",     test_loss),
        ("Metrics",           test_metrics),
        ("2-Epoch Training",  test_training),
        ("Eval Script",       test_eval),
    ]

    results = {}
    for name, fn in tests:
        try:
            fn()
            results[name] = True
        except SystemExit:
            results[name] = False
        except Exception as e:
            results[name] = False
            print(f"\n{FAIL} {name}: {e}")

    # Final summary
    print(f"\n{'='*55}")
    print("  FINAL RESULTS")
    print(f"{'='*55}")
    all_pass = True
    for name, passed in results.items():
        status = "PASS ✓" if passed else "FAIL ✗"
        print(f"  {status}  {name}")
        if not passed:
            all_pass = False

    print(f"{'='*55}")
    if all_pass:
        print("  ALL TESTS PASSED — Safe to go to Colab T4")
        print("  Next: Upload project to Drive and open Colab")
    else:
        failed = [k for k, v in results.items() if not v]
        print(f"  FAILED TESTS: {failed}")
        print("  Fix errors above before going to Colab")
    print(f"{'='*55}\n")