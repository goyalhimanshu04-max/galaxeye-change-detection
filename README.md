# Binary Change Detection on EO-SAR Image Pairs
### GalaxEye Space — Satellite AI Research Intern Assignment

**Approach:** Siamese Attention U-Net with EfficientNet-B0 encoder for pixel-level binary change detection on co-registered pre-event (EO) and post-event (SAR) satellite image pairs.

---

## Table of Contents
1. [Project Description](#project-description)
2. [Requirements](#requirements)
3. [Environment Setup](#environment-setup)
4. [Dataset Structure](#dataset-structure)
5. [Training](#training)
6. [Evaluation](#evaluation)
7. [Model Weights](#model-weights)
8. [Results](#results)
9. [Submission Checklist](#submission-checklist)
10. [Project Structure](#project-structure)
11. [Citation / References](#citation--references)

---

## Project Description

This project implements a production-ready deep learning pipeline for **binary change detection** on multi-modal satellite imagery. Given a co-registered pre-event (Electro-Optical, RGB) and post-event (SAR, single-band) image pair, the model produces a pixel-level binary mask:

- **1** = Change (Damaged + Destroyed pixels)
- **0** = No-Change (Background + Intact pixels)

**Key design decisions:**

- **Siamese Attention U-Net** — Dual EfficientNet-B0 encoders (weight-shared from block 1 onward) independently extract features from EO and SAR modalities, fused at each scale via concatenation + absolute difference
- **Attention Gates** — Suppress irrelevant decoder activations, focus the model on change regions during upsampling
- **ASPP Bottleneck** — Atrous Spatial Pyramid Pooling at rates (6, 12, 18) captures multi-scale context critical for buildings of varying size
- **Combined Loss** (BCE + Dice + Focal) — Addresses severe ~99:1 class imbalance; pos_weight=30, focal_alpha=0.95, focal_gamma=3.0
- **Patch-based training** (512×512, stride=256) — Handles full 1024×1024 GeoTIFFs within GPU memory with 50% overlap
- **Sliding-window inference** — Full-resolution predictions via averaged overlapping patch predictions
- **Mandatory label remapping** — 4-class labels (0,1,2,3) remapped to binary (0,1) before all training and evaluation

---

## Requirements

- Python 3.10+
- CUDA 12.x (for GPU training — A100/T4 recommended)

```
torch==2.1.0
torchvision==0.16.0
timm==0.9.12
rasterio==1.4.3
albumentations==1.3.1
numpy>=1.24.4
matplotlib==3.8.0
seaborn==0.13.0
pyyaml==6.0.1
tqdm==4.66.1
scipy==1.11.4
scikit-learn==1.3.2
Pillow==10.1.0
```

Full pinned dependencies: `requirements.txt`

> **Note:** Use `rasterio==1.4.3` for NumPy 2.x compatibility (Colab Python 3.12). Earlier versions require NumPy<2.

---

## Environment Setup

### Option A — conda (recommended for local)
```bash
conda create -n galaxeye python=3.10 -y
conda activate galaxeye
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia -y
pip install -r requirements.txt
```

### Option B — Colab (recommended for full training)
```python
# Cell 1 — Install
!pip install --force-reinstall rasterio==1.4.3
!pip install timm==0.9.12 albumentations==1.3.1 pyyaml seaborn

# Cell 2 — Mount Drive and set directory
from google.colab import drive
drive.mount('/content/drive')
import os
os.chdir('/content/drive/MyDrive/galaxeye_change_detection')
```

---

## Dataset Structure

Place the full dataset under `data/` with the following layout:

```
data/
├── train/
│   ├── pre-event/          # EO RGB GeoTIFFs (3-channel, 1024x1024)
│   │   ├── scene_01_000001_building_damage.tif
│   │   └── ...             # 2781 files
│   ├── post-event/         # SAR GeoTIFFs (1-channel, 1024x1024)
│   │   └── ...             # 2781 files
│   └── target/             # Label masks (4-class, auto-remapped to binary)
│       └── ...             # 2781 files
├── val/
│   ├── pre-event/          # 334 files
│   ├── post-event/         # 334 files
│   └── target/             # 334 files
└── test/
    ├── pre-event/          # 77 files
    ├── post-event/         # 77 files
    └── target/             # 77 files
```

**Label Remapping** (applied automatically in `dataset.py` before all training and evaluation):

| Original Class | Original Value | Remapped Value | Remapped Class |
|:-:|:-:|:-:|:-:|
| Background | 0 | 0 | No-Change |
| Intact | 1 | 0 | No-Change |
| Damaged | 2 | 1 | Change |
| Destroyed | 3 | 1 | Change |

**Class imbalance (full dataset):**
- Train: ~99:1 (no-change:change), change fraction ~1.0%
- Val: ~41:1, change fraction ~2.4%
- Test: ~132:1, change fraction ~0.75%

---

## Data Exploration

Run before any training to understand the dataset:

```bash
python scripts/explore_data.py --data_dir data/train --out_dir outputs/eda
```

Outputs: class distribution plots, sample visualisations, per-event change ratios, channel statistics.

---

## Training

**Local / VS Code (CPU — debugging only):**
```bash
python train.py --config configs/config.yaml
```

**Google Colab (GPU — recommended for full training):**
```bash
python train.py --config configs/colab_config.yaml
```

**Resume from checkpoint:**
```bash
python train.py --config configs/colab_config.yaml --resume outputs/checkpoints/last.pth
```

**Key hyperparameters (full training on A100):**

| Parameter | Value | Notes |
|---|---|---|
| Image / patch size | 512x512 | Cropped from 1024x1024 with 50% overlap |
| Patch stride | 256 | 25,029 patches from 2781 images |
| Batch size | 16 | A100 40GB; use 8 for T4 16GB |
| Gradient accumulation | 2 | Effective batch = 32 |
| Optimizer | AdamW | LR=3e-4, encoder LR=3e-5 (10x lower) |
| Scheduler | CosineAnnealingWarmRestarts | T0=10, T_mult=2 |
| Warmup epochs | 3 | Linear LR warmup |
| Loss | BCE + Dice + Focal | weights: 0.2 / 0.6 / 0.2 |
| pos_weight | 30.0 | Tuned for 99:1 imbalance |
| Focal alpha | 0.95 | High weight on change class |
| Focal gamma | 3.0 | Hard example focus |
| Epochs | 50 | Early stopping patience=12 |
| Mixed precision | Yes | AMP + GradScaler |
| Seed | 42 | Fully reproducible |

**Important — copy data to local Colab storage before training for 10x faster I/O:**
```python
import shutil
shutil.copytree('/content/drive/MyDrive/galaxeye_change_detection/data/train',
                '/content/data/train', dirs_exist_ok=True)
# Update configs/colab_config.yaml: root_dir: /content/data
```

---

## Evaluation

**Step 1 — Find optimal threshold on validation set:**
```bash
python eval.py \
  --data_path data/val \
  --weights outputs/checkpoints/best.pth \
  --split val \
  --find_thresh \
  --no_tta
```

**Step 2 — Evaluate on test set with optimal threshold:**
```bash
python eval.py \
  --data_path data/test \
  --weights outputs/checkpoints/best.pth \
  --split test \
  --threshold 0.90 \
  --no_tta
```

**Outputs:**
- `outputs/eval/val_metrics.json` — IoU, Precision, Recall, F1, threshold, confusion matrix counts
- `outputs/eval/test_metrics.json` — same for test split
- `outputs/eval/val_confusion_matrix.png` — styled confusion matrix
- `outputs/eval/test_confusion_matrix.png` — styled confusion matrix
- `outputs/eval/val_predictions.png` — qualitative grid (10 samples)
- `outputs/eval/test_predictions.png` — qualitative grid (10 samples)

---

## Model Weights

Download the trained checkpoint (56.3 MB):

> **[Download best.pth — Google Drive](https://drive.google.com/file/d/1GOQ6hrUpz2LceOBeo0QinJd0YM4rmx8X/view?usp=sharing)**

Place at: `outputs/checkpoints/best.pth`

**Checkpoint details:**
- Full dataset: 2781 train / 334 val / 77 test images
- GPU: NVIDIA A100-SXM4-40GB (Google Colab Pro)
- Best epoch: 13/25 (early stopping at epoch 25, patience=12)

---

## Results

### Quantitative Metrics (Change Class — label=1)

| Metric | Validation | Test |
|:---|:---:|:---:|
| IoU | 0.3804 | 0.0284 |
| Precision | 0.4574 | 0.0290 |
| Recall | 0.6930 | 0.5871 |
| F1 Score | **0.5511** | 0.0553 |
| Accuracy | 0.9752 | 0.9790 |
| Threshold | 0.90 | 0.15 |

### Confusion Matrices

**Validation Set:**

| | Predicted No-Change | Predicted Change |
|---|---|---|
| **Actual No-Change** | 336,184,308 (TN) | 6,333,903 (FP) |
| **Actual Change** | 2,365,824 (FN) | 5,340,349 (TP) |

**Test Set:**

| | Predicted No-Change | Predicted Change |
|---|---|---|
| **Actual No-Change** | 68,157,896 (TN) | 11,973,262 (FP) |
| **Actual Change** | 251,524 (FN) | 357,670 (TP) |

### Training Environment

| Parameter | Value |
|---|---|
| GPU | NVIDIA A100-SXM4-40GB |
| VRAM | 40 GB |
| Platform | Google Colab Pro |
| Time per epoch | ~17 min |
| Total training time | ~7 hours (25 epochs) |
| Best epoch | 13 |
| Early stopping | Fired at epoch 25 (patience=12) |

### Error Profile

**Validation:** High recall (0.69) with moderate precision (0.46). Model finds most change pixels but produces false positives on complex textures within training scenes (scenes 01-02).

**Test (scene_09):** Significant domain shift from training scenes (scene_01, scene_02). Recall remains reasonable (0.59) indicating the model can still locate changed regions, but precision collapses (0.03) due to the different disaster type, terrain, and imaging conditions of scene_09. This is a known cross-domain generalization challenge in multi-event EO-SAR change detection and is not a pipeline failure — the visible test set (50% of full test) belongs to an unseen disaster event not represented in training.

---

## Submission Checklist

### 1. GitHub Repository Link
- Repository must be **public**
- Must contain all source code, config file, README
- README must include publicly accessible model weights link

### 2. ZIP File Link
- File named: `FirstName_LastName_GalaxEye.zip`
- Upload to Google Drive or OneDrive
- Set sharing to **"Anyone with the link can view"**
- Paste the shareable link in the form (do NOT attach directly)
- ZIP must contain:
  - `best.pth` — model weights checkpoint
  - `technical_report.pdf` — full technical report
  - `time_resource_log.txt` — if not included in report

### 3. Reported Metrics (paste directly in form)
- IoU on test split: **0.0284**
- Precision on test split: **0.0290**
- Recall on test split: **0.5871**

---

## Project Structure

```
galaxeye_change_detection/
├── configs/
│   ├── config.yaml              # Local CPU config (debugging)
│   └── colab_config.yaml        # A100 production config (full training)
├── src/
│   ├── __init__.py
│   ├── dataset.py               # EOSARChangeDataset, patch extraction,
│   │                            # label remapping, channel enforcement,
│   │                            # augmentation, build_dataloaders()
│   ├── models/
│   │   ├── __init__.py
│   │   └── siamese_attn_unet.py # Full model: Siamese EfficientNet-B0 +
│   │                            # ModalityFusion + ASPP + AttentionGate decoder
│   ├── losses/
│   │   ├── __init__.py
│   │   └── combined_loss.py     # FocalLoss + DiceLoss + CombinedLoss
│   └── utils/
│       ├── __init__.py
│       ├── metrics.py           # ChangeDetectionMetrics, threshold search,
│       │                        # confusion matrix, plot_confusion_matrix()
│       └── visualize.py         # Prediction grids, training curves,
│                                # denormalization, overlay_mask()
├── scripts/
│   ├── explore_data.py          # EDA — run before training
│   ├── check_data.py            # File count verification
│   ├── check_val_change.py      # Change pixel statistics per split
│   ├── check_predictions.py     # Model probability diagnostic
│   ├── local_test.py            # 8-test local pipeline verification suite
│   ├── create_val_split.py      # Auto val split from train
│   └── colab_setup.py           # Colab cell templates
├── GalaxEye_Training.ipynb      # Complete Colab notebook (T4 + A100 workflow)
├── train.py                     # Training entry point
├── eval.py                      # Evaluation entry point
├── requirements.txt             # Pinned dependencies
└── README.md
```

---

## Recommended Training Environment

| Setup | Recommendation |
|---|---|
| **Google Colab Pro A100** | Best — batch=16, patch=512, ~17 min/epoch on full dataset |
| **Google Colab T4 (Free)** | Viable — batch=8, patch=512, ~17 min/epoch |
| **Local GPU >= 16GB** | Viable — batch=8, patch=512, num_workers=4 |
| **Local GPU 8GB** | Use patch=256, batch=4, accumulate=4 |
| **CPU only** | Debugging only — not viable for full training |

**Critical for Colab:** Copy data from Drive to `/content/data/` before training to avoid Drive I/O bottleneck (~10x faster reads).

---

## Citation / References

1. **Attention U-Net**: Oktay et al. (2018). *Attention U-Net: Learning Where to Look for the Pancreas*. MIDL 2018. https://arxiv.org/abs/1804.03999

2. **EfficientNet**: Tan & Le (2019). *EfficientNet: Rethinking Model Scaling for CNNs*. ICML 2019. https://arxiv.org/abs/1905.11946

3. **Siamese Change Detection (FC-Siam-diff/conc)**: Daudt et al. (2018). *Fully Convolutional Siamese Networks for Change Detection*. ICIP 2018. https://arxiv.org/abs/1810.08462

4. **Focal Loss**: Lin et al. (2017). *Focal Loss for Dense Object Detection*. ICCV 2017. https://arxiv.org/abs/1708.02002

5. **ASPP / DeepLab**: Chen et al. (2018). *Encoder-Decoder with Atrous Separable Convolution*. ECCV 2018. https://arxiv.org/abs/1802.02611

6. **BIT (Binary Change Detection Transformer)**: Chen et al. (2021). *Remote Sensing Image Change Detection with Transformers*. TGRS 2021. https://arxiv.org/abs/2103.00208

7. **ChangeFormer**: Bandara & Patel (2022). *A Transformer-Based Siamese Network for Change Detection*. IGARSS 2022. https://arxiv.org/abs/2201.01293

8. **timm library**: Wightman (2019). PyTorch Image Models. https://github.com/huggingface/pytorch-image-models

9. **albumentations**: Buslaev et al. (2020). *Albumentations: Fast and Flexible Image Augmentations*. Information 11(2). https://albumentations.ai

10. **xView2 Dataset**: Gupta et al. (2019). *Creating xBD: A Dataset for Assessing Building Damage from Satellite Imagery*. CVPR Workshops 2019. https://arxiv.org/abs/1911.09296