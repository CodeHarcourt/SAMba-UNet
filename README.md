<div align="center">
  <h1>SAMba-UNet</h1>
  <p>SAM2-guided VMamba U-Net with HOACM fusion and a DFFR refiner.</p>
</div>

## Overview
SAMba-UNet is a research segmentation model that combines:
- A VMamba/VSSM-style U-Net backbone (encoder–decoder).
- Multi-scale features from a SAM2 image encoder.
- HOACM blocks for cross-branch feature fusion.
- A Dynamic Feature Fusion Refiner (DFFR) used as the adapter/refiner module.

This repository is prepared for public release (no hard-coded local paths or personal/server information).

## Contents
- [Installation](#installation)
- [SAM2 Dependency](#sam2-dependency)
- [Replace SAM2 Adapter with DFFR](#replace-sam2-adapter-with-dffr)
- [Training](#training)
- [File Structure](#file-structure)
- [Acknowledgements](#acknowledgements)

## Installation
### 1) Clone
```bash
git clone https://github.com/CodeHarcourt/SAMba-UNet.git
cd SAMba-UNet
```

### 2) Python environment
- Python 3.10+ recommended
- PyTorch + torchvision
- Common scientific stack (numpy, scipy, scikit-image, SimpleITK, nibabel, tqdm, etc.)

If your PyTorch build requires it, install:
```bash
pip install sympy
```

### 3) Build extensions (optional, but recommended)
```bash
cd causal-conv1d
python setup.py install
cd ..

cd mamba
python setup.py install
cd ..
```

## SAM2 Dependency
SAMba-UNet relies on the SAM2 image encoder implementation (`sam2/` + `sam2_configs/`).

You must download a SAM2 (or SAM2-UNet) repository that contains these two folders, then make them importable.

### Option A (recommended): copy into this repo
Place the following folders at the root of this repo:
```
SAMba-UNet/
  sam2/
  sam2_configs/
```

### Option B: keep SAM2 elsewhere and set PYTHONPATH
```bash
export PYTHONPATH=/path/to/SAM2_REPO:$PYTHONPATH
```

## Replace SAM2 Adapter with DFFR
The original SAM2 Hiera backbone includes an `Adapter` module in:
`sam2/modeling/backbones/hieradet.py`.

To use SAMba-UNet's DFFR implementation as the adapter/refiner, replace the `Adapter` class with a wrapper around [DFFR.py](DFFR.py).

Example patch:
```python
import torch
import torch.nn as nn

from DFFR import DFFR


class Adapter(nn.Module):
    def __init__(self, dim, reduction=16):
        super().__init__()
        self.dffr = DFFR(channels=dim, reduction=reduction)

    def forward(self, x):
        # x: (B, H, W, C) in SAM2 Hiera blocks
        y = x.permute(0, 3, 1, 2).contiguous()
        y = self.dffr(y)
        return y.permute(0, 2, 3, 1).contiguous()
```

## Training
All training scripts live under `code/` and follow the original Mamba-UNet-style CLI.

Example (2D supervised):
```bash
cd code
python train_fully_supervised_2D_VIM.py --root_path ../data/ACDC --exp ACDC/SAMbaUNet --max_iterations 10000 --batch_size 24 --num_classes 4
```

## File Structure
```
SAMba-UNet/
  code/                       # training pipeline, dataloaders, networks
    networks/
      Component/HOACM.py       # HOACM fusion block
      mamba_sys.py             # VSSM backbone with SAM2 feature fusion
      sam2_encoder.py          # SAM2 encoder wrapper (feature extraction + projection)
  DFFR.py                      # Dynamic Feature Fusion Refiner (adapter/refiner)
  mamba/                       # mamba implementation (as included in this repo)
  causal-conv1d/               # causal-conv1d implementation (as included in this repo)
```

## Acknowledgements
- SAM2 (Meta) and its configuration system
- Mamba / VMamba and related open-source implementations
- U-Net-style medical image segmentation pipelines
