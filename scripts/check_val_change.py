import os
import glob
import rasterio
import numpy as np
import sys
sys.path.insert(0, '.')
from src.dataset import remap_labels

for split in ['train', 'val', 'test']:
    files = sorted(glob.glob(f'data/{split}/target/*.tif'))
    total_change = 0
    total_px = 0
    images_with_change = 0

    for f in files:
        with rasterio.open(f) as src:
            arr = src.read(1).astype('uint8')
        mask = remap_labels(arr)
        ch = (mask == 1).sum()
        total_change += ch
        total_px += mask.size
        if ch > 0:
            images_with_change += 1

    print(f"\n[{split.upper()}]")
    print(f"  Total images        : {len(files)}")
    print(f"  Images with change  : {images_with_change}/{len(files)}")
    print(f"  Total change pixels : {total_change:,}")
    print(f"  Change fraction     : {100*total_change/total_px:.4f}%")
    print(f"  Imbalance ratio     : {(total_px-total_change)/max(total_change,1):.1f}:1")