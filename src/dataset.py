"""
EO-SAR Change Detection Dataset
Handles co-registered pre-event (EO) and post-event (SAR) GeoTIFF pairs.
Supports patch-based training for full 1024×1024 images.
"""

import os
import glob
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import rasterio
from rasterio.windows import Window
import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import List, Tuple, Optional, Dict


# ── Label Remapping ──────────────────────────────────────────────────────────
LABEL_REMAP = {0: 0, 1: 0, 2: 1, 3: 1}  # Background/Intact→0, Damaged/Destroyed→1

def remap_labels(mask: np.ndarray) -> np.ndarray:
    """Apply mandatory label remapping to convert 4-class to binary."""
    remapped = np.zeros_like(mask, dtype=np.uint8)
    for orig, new in LABEL_REMAP.items():
        remapped[mask == orig] = new
    return remapped


# ── Patch Extraction ─────────────────────────────────────────────────────────
def extract_patches(h: int, w: int, patch_size: int, stride: int) -> List[Tuple[int,int]]:
    """Return top-left (row, col) coordinates for all patches."""
    coords = []
    r = 0
    while r + patch_size <= h:
        c = 0
        while c + patch_size <= w:
            coords.append((r, c))
            c += stride
        # Ensure last column is covered
        if c - stride + patch_size < w:
            coords.append((r, w - patch_size))
        r += stride
    # Ensure last row is covered
    if r - stride + patch_size < h:
        r = h - patch_size
        c = 0
        while c + patch_size <= w:
            coords.append((r, c))
            c += stride
        if c - stride + patch_size < w:
            coords.append((r, w - patch_size))
    return list(set(coords))


# ── Augmentation Builders ─────────────────────────────────────────────────────
def build_train_transforms(cfg: dict) -> A.Compose:
    aug = cfg.get("augmentation", {}).get("train", {})
    transforms = []
    
    if aug.get("horizontal_flip"): transforms.append(A.HorizontalFlip(p=0.5))
    if aug.get("vertical_flip"):   transforms.append(A.VerticalFlip(p=0.5))
    if aug.get("rotate_90"):       transforms.append(A.RandomRotate90(p=0.5))
    
    rr = aug.get("random_rotate")
    if rr: transforms.append(A.Rotate(limit=rr["limit"], p=rr.get("p", 0.5),
                                        border_mode=0))
    
    et = aug.get("elastic_transform")
    if et: transforms.append(A.ElasticTransform(
        alpha=et["alpha"], sigma=et["sigma"], p=et.get("p", 0.3)))
    
    gd = aug.get("grid_distortion")
    if gd: transforms.append(A.GridDistortion(p=gd.get("p", 0.2)))
    
    # Photometric — applied to all channels (EO + SAR treated uniformly here)
    bc = aug.get("brightness_contrast")
    if bc: transforms.append(A.RandomBrightnessContrast(
        brightness_limit=bc["brightness_limit"],
        contrast_limit=bc["contrast_limit"], p=bc.get("p", 0.5)))
    
    blur = aug.get("blur")
    if blur: transforms.append(A.Blur(blur_limit=blur["blur_limit"], p=blur.get("p", 0.2)))
    
    gn = aug.get("gaussian_noise")
    if gn: transforms.append(A.GaussNoise(
        var_limit=tuple(gn["var_limit"]), p=gn.get("p", 0.3)))
    
    cd = aug.get("coarse_dropout")
    if cd: transforms.append(A.CoarseDropout(
        max_holes=cd["max_holes"], max_height=cd["max_height"],
        max_width=cd["max_width"], p=cd.get("p", 0.3)))
    
    return A.Compose(transforms, additional_targets={"image2": "image"})


def build_val_transforms() -> A.Compose:
    """No augmentation for val/test — normalization is done in dataset."""
    return A.Compose([], additional_targets={"image2": "image"})


# ── Core Dataset ─────────────────────────────────────────────────────────────
class EOSARChangeDataset(Dataset):
    """
    Loads co-registered EO (pre-event) and SAR (post-event) GeoTIFF pairs.
    
    Directory structure expected:
        root/
          pre-event/   *.tif   (3-channel RGB EO)
          post-event/  *.tif   (1-channel SAR)
          target/      *.tif   (label mask, 4-class → remapped to binary)
    
    For training: patch-based loading (patch_size x patch_size crops).
    For inference: returns full images.
    """
    
    def __init__(
        self,
        root_dir: str,
        cfg: dict,
        split: str = "train",
        transform: Optional[A.Compose] = None,
        patch_based: bool = True,
    ):
        self.root_dir = root_dir
        self.cfg = cfg
        self.split = split
        self.transform = transform
        self.patch_based = patch_based and (split == "train")
        
        data_cfg = cfg["data"]
        self.patch_size = data_cfg.get("image_size", 512)
        self.stride = data_cfg.get("patch_stride", 256)
        
        # EO normalization
        self.eo_mean = np.array(data_cfg["eo_mean"], dtype=np.float32) / 255.0
        self.eo_std  = np.array(data_cfg["eo_std"],  dtype=np.float32) / 255.0
        # SAR normalization
        self.sar_mean = np.array(data_cfg["sar_mean"], dtype=np.float32) / 255.0
        self.sar_std  = np.array(data_cfg["sar_std"],  dtype=np.float32) / 255.0
        
        # Discover files
        split_dir = os.path.join(root_dir, data_cfg.get(f"{split}_dir", split))
        self.pre_dir  = os.path.join(split_dir, "pre-event")
        self.post_dir = os.path.join(split_dir, "post-event")
        self.tgt_dir  = os.path.join(split_dir, "target")
        
        pre_files = sorted(glob.glob(os.path.join(self.pre_dir, "*.tif")))
        if not pre_files:
            raise FileNotFoundError(f"No .tif files found in {self.pre_dir}")
        
        self.file_names = [os.path.basename(f) for f in pre_files]
        
        # Build patch index for training
        if self.patch_based:
            self._build_patch_index()
        
        print(f"[{split}] {len(self.file_names)} images | "
              f"{'patch-based: ' + str(len(self.patch_index)) + ' patches' if self.patch_based else 'full-image mode'}")
    
    def _build_patch_index(self):
        """Pre-compute all (file_idx, row, col) patch coordinates."""
        self.patch_index = []
        # Use full_image_size from config to avoid reading every file
        h = w = self.cfg["data"].get("full_image_size", 1024)
        coords = extract_patches(h, w, self.patch_size, self.stride)
        for file_idx in range(len(self.file_names)):
            for r, c in coords:
                self.patch_index.append((file_idx, r, c))
    
    def _load_geotiff(self, path: str, window: Optional[Window] = None) -> np.ndarray:
        """Load a GeoTIFF, optionally with a windowed read."""
        with rasterio.open(path) as src:
            if window is not None:
                return src.read(window=window).astype(np.float32)
            return src.read().astype(np.float32)
    
    def _normalize_eo(self, arr: np.ndarray) -> np.ndarray:
        """Normalize EO image: uint8→float, then z-score."""
        arr = arr / 255.0
        arr = (arr - self.eo_mean[:, None, None]) / (self.eo_std[:, None, None] + 1e-7)
        return arr
    
    def _normalize_sar(self, arr: np.ndarray) -> np.ndarray:
        """Normalize SAR image: uint8→float, then z-score."""
        arr = arr / 255.0
        arr = (arr - self.sar_mean[:, None, None]) / (self.sar_std[:, None, None] + 1e-7)
        return arr
    
    def __len__(self) -> int:
        if self.patch_based:
            return len(self.patch_index)
        return len(self.file_names)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.patch_based:
            file_idx, r, c = self.patch_index[idx]
            window = Window(c, r, self.patch_size, self.patch_size)
        else:
            file_idx = idx
            window = None
        
        fname = self.file_names[file_idx]
        
        pre_path  = os.path.join(self.pre_dir,  fname)
        post_path = os.path.join(self.post_dir, fname)
        tgt_path  = os.path.join(self.tgt_dir,  fname)
        
        # Load arrays: (C, H, W)
        eo  = self._load_geotiff(pre_path,  window)   # (3, H, W)
        sar = self._load_geotiff(post_path, window)   # (1, H, W)
        tgt = self._load_geotiff(tgt_path,  window)   # (1, H, W)
        
                # Force EO to exactly 3 channels
        if eo.shape[0] == 1:
            eo = np.repeat(eo, 3, axis=0)             # grayscale → RGB
        elif eo.shape[0] > 3:
            eo = eo[:3]                                # take first 3 channels only

        # Force SAR to exactly 1 channel
        if sar.shape[0] > 1:
            sar = sar[:1]                              # take first band only
        elif sar.shape[0] == 0:
            raise ValueError(f"SAR file has 0 channels: {post_path}")

        # Remap labels
        tgt = remap_labels(tgt[0].astype(np.uint8))   # (H, W) binary
        
        # Albumentations expects HWC
        eo_hwc  = np.transpose(eo,  (1, 2, 0))        # (H, W, 3)
        sar_hwc = np.transpose(sar, (1, 2, 0))        # (H, W, 1)
        
        if self.transform is not None:
            # Concatenate to pass through single albumentations call
            # EO as "image", SAR as "image2", mask as "mask"
            result = self.transform(image=eo_hwc, image2=sar_hwc, mask=tgt)
            eo_hwc  = result["image"]
            sar_hwc = result["image2"]
            tgt     = result["mask"]
        
        # Normalize (CHW)
        eo_chw  = np.transpose(eo_hwc,  (2, 0, 1)) if isinstance(eo_hwc,  np.ndarray) else eo_hwc.permute(2,0,1)
        sar_chw = np.transpose(sar_hwc, (2, 0, 1)) if isinstance(sar_hwc, np.ndarray) else sar_hwc.permute(2,0,1)
        
        if isinstance(eo_chw, np.ndarray):
            eo_chw  = self._normalize_eo(eo_chw)
            sar_chw = self._normalize_sar(sar_chw)
            tgt_t   = torch.from_numpy(tgt).long()
            eo_t    = torch.from_numpy(eo_chw).float()
            sar_t   = torch.from_numpy(sar_chw).float()
        else:
            eo_t  = eo_chw.float()
            sar_t = sar_chw.float()
            tgt_t = tgt.long() if hasattr(tgt, 'long') else torch.from_numpy(np.array(tgt)).long()

        # Ensure returned tensors have consistent channel dims
        # EO → (3, H, W)
        if isinstance(eo_t, torch.Tensor):
            if eo_t.dim() == 2:
                eo_t = eo_t.unsqueeze(0).repeat(3, 1, 1)
            elif eo_t.size(0) == 1:
                eo_t = eo_t.repeat(3, 1, 1)
            elif eo_t.size(0) > 3:
                eo_t = eo_t[:3]

        # SAR → (1, H, W)
        if isinstance(sar_t, torch.Tensor):
            if sar_t.dim() == 2:
                sar_t = sar_t.unsqueeze(0)
            elif sar_t.size(0) > 1:
                sar_t = sar_t[:1]

        return {
            "eo":   eo_t,       # (3, H, W) normalized
            "sar":  sar_t,      # (1, H, W) normalized
            "mask": tgt_t,      # (H, W) binary {0, 1}
            "fname": fname,
        }


# ── Dataloader Factory ────────────────────────────────────────────────────────
def build_dataloaders(cfg: dict) -> Dict[str, DataLoader]:
    """Build train, val, and test dataloaders."""
    root = cfg["data"]["root_dir"]
    train_tf = build_train_transforms(cfg)
    val_tf   = build_val_transforms()
    
    datasets = {
        "train": EOSARChangeDataset(root, cfg, "train", train_tf, patch_based=True),
        "val":   EOSARChangeDataset(root, cfg, "val",   val_tf,   patch_based=False),
        "test":  EOSARChangeDataset(root, cfg, "test",  val_tf,   patch_based=False),
    }
    
    tr_cfg = cfg["training"]
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=tr_cfg["batch_size"],
            shuffle=True,
            num_workers=tr_cfg.get("num_workers", 4),
            pin_memory=tr_cfg.get("pin_memory", True),
            drop_last=True,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=tr_cfg.get("batch_size", 4),
            shuffle=False,
            num_workers=tr_cfg.get("num_workers", 4),
            pin_memory=True,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=cfg["inference"].get("batch_size", 4),
            shuffle=False,
            num_workers=tr_cfg.get("num_workers", 4),
            pin_memory=True,
        ),
    }
    return loaders