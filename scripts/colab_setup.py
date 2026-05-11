"""
Google Colab Setup Script
=========================
Run this as the FIRST cell in your Colab notebook.
Sets up the environment, mounts Drive, and verifies GPU.

Usage in Colab — paste each block as a separate cell:
"""

# ════════════════════════════════════════════════════════════
# CELL 1 — Mount Google Drive
# ════════════════════════════════════════════════════════════
"""
from google.colab import drive
drive.mount('/content/drive')
"""

# ════════════════════════════════════════════════════════════
# CELL 2 — Install dependencies
# ════════════════════════════════════════════════════════════
"""
%%capture
!pip install timm==0.9.12 rasterio==1.3.9 albumentations==1.3.1 pyyaml
"""

# ════════════════════════════════════════════════════════════
# CELL 3 — Verify GPU
# ════════════════════════════════════════════════════════════
"""
import torch
print(f"GPU available : {torch.cuda.is_available()}")
print(f"GPU name      : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
print(f"VRAM          : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
      if torch.cuda.is_available() else "")
!nvidia-smi
"""

# ════════════════════════════════════════════════════════════
# CELL 4 — Set project directory
# ════════════════════════════════════════════════════════════
"""
import os
PROJECT_DIR = "/content/drive/MyDrive/galaxeye_change_detection"
os.chdir(PROJECT_DIR)
print("Working directory:", os.getcwd())
print("Contents:", os.listdir("."))
"""

# ════════════════════════════════════════════════════════════
# CELL 5 — Verify data
# ════════════════════════════════════════════════════════════
"""
import glob
for split in ["train", "val", "test"]:
    for sub in ["pre-event", "post-event", "target"]:
        path = f"data/{split}/{sub}"
        n = len(glob.glob(f"{path}/*.tif"))
        print(f"{path}: {n} files")
"""

# ════════════════════════════════════════════════════════════
# CELL 6 — Run EDA (optional but recommended)
# ════════════════════════════════════════════════════════════
"""
!python scripts/explore_data.py --data_dir data/train --out_dir outputs/eda
"""

# ════════════════════════════════════════════════════════════
# CELL 7 — Start Training
# ════════════════════════════════════════════════════════════
"""
!python train.py --config configs/config.yaml
"""

# ════════════════════════════════════════════════════════════
# CELL 8 — Resume if Colab disconnects
# ════════════════════════════════════════════════════════════
"""
!python train.py --config configs/config.yaml --resume outputs/checkpoints/last.pth
"""

# ════════════════════════════════════════════════════════════
# CELL 9 — Evaluate on test set
# ════════════════════════════════════════════════════════════
"""
!python eval.py \
    --data_path data/test \
    --weights   outputs/checkpoints/best.pth \
    --split     test \
    --find_thresh
"""

# ════════════════════════════════════════════════════════════
# CELL 10 — Find optimal threshold on val first
# ════════════════════════════════════════════════════════════
"""
!python eval.py \
    --data_path data/val \
    --weights   outputs/checkpoints/best.pth \
    --split     val \
    --find_thresh
"""

# ════════════════════════════════════════════════════════════
# COLAB TIPS
# ════════════════════════════════════════════════════════════
"""
1. Runtime → Change runtime type → GPU → A100 (Pro) or T4 (Free)
2. All outputs auto-save to Drive — safe against disconnections
3. If disconnected mid-training → use Cell 8 to resume from last.pth
4. Training time estimates:
   - T4  (16GB): ~15-20 min/epoch → 50 epochs ≈ 15 hrs (use early stopping)
   - A100(40GB): ~5-7  min/epoch → 50 epochs ≈ 5  hrs
5. Recommended batch sizes:
   - T4  : batch_size=8,  accumulate_grad_batches=2  (effective=16)
   - A100: batch_size=16, accumulate_grad_batches=2  (effective=32)
"""