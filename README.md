# HW4: Image Restoration using PromptIR

**Student ID:** 412540009  
**Name:** Phung Huu Tai

## Introduction

This project implements **PromptIR** for all-in-one image restoration, handling both rain and snow degradation with a single model. PromptIR leverages prompt learning within a Transformer-based encoder-decoder architecture to adaptively restore different types of degradation without explicit degradation type information.

## Environment Setup

```bash
# Create conda environment
conda create -n hw4 python=3.9 -y
conda activate hw4

# Install dependencies
pip install -r requirements.txt
```

## Dataset Structure

```
data/
├── train/
│   ├── degraded/
│   │   ├── rain-1.png ... rain-1600.png
│   │   └── snow-1.png ... snow-1600.png
│   └── clean/
│       ├── rain_clean-1.png ... rain_clean-1600.png
│       └── snow_clean-1.png ... snow_clean-1600.png
└── test/
    └── degraded/
        ├── 0.png ... 99.png
```

## Usage

### Training

```bash
python train.py \
    --data_dir ./data/train \
    --save_dir ./checkpoints \
    --batch_size 4 \
    --patch_size 128 \
    --epochs 200 \
    --lr 3e-4
```

### Inference (Generate Submission)

```bash
python inference.py \
    --test_dir ./data/test \
    --checkpoint ./checkpoints/best_model.pth \
    --output ./pred.npz
```

For large images that cause OOM, use tiled inference:
```bash
python inference.py \
    --test_dir ./data/test \
    --checkpoint ./checkpoints/best_model.pth \
    --output ./pred.npz \
    --tile_size 256 \
    --tile_overlap 32
```

### Submission

1. The output `pred.npz` contains restored images with:
   - Keys: filenames (e.g., '0.png', '1.png', ...)
   - Values: NumPy arrays with shape (3, H, W), dtype uint8 (0-255)
2. Compress `pred.npz` into a zip file and submit to CodaBench.

## Performance Snapshot

**CodaBench Leaderboard (Rank 62, PSNR: 30.21)**

![Leaderboard](assets/leaderboard.png)

## References

- Potlapalli, V., Zamir, S. W., Khan, S., & Khan, F. S. (2023). PromptIR: Prompting for All-in-One Blind Image Restoration. NeurIPS 2023.
- Zamir, S. W., et al. (2022). Restormer: Efficient Transformer for High-Resolution Image Restoration. CVPR 2022.
