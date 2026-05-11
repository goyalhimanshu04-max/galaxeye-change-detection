import os, sys, yaml, torch
sys.path.insert(0, os.getcwd())
from src.dataset import build_dataloaders

cfg = yaml.safe_load(open('configs/config.yaml'))
# Use single-worker for quick local check
cfg['training']['num_workers'] = 0
cfg['training']['batch_size'] = 4

loaders = build_dataloaders(cfg)
loader = loaders['train']
batch = next(iter(loader))
print('keys:', list(batch.keys()))
print('eo.shape =', batch['eo'].shape)
print('sar.shape =', batch['sar'].shape)
print('mask.shape =', batch['mask'].shape)
print('fname[0] =', batch['fname'][0])
print('eo dtype =', batch['eo'].dtype, 'sar dtype =', batch['sar'].dtype)
