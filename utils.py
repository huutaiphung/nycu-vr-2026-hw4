"""
Utility functions for image restoration.
"""

import torch
import numpy as np
import random
import os


def set_seed(seed=42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def calc_psnr(pred, target, max_val=1.0):
    """
    Calculate PSNR between predicted and target images.
    Args:
        pred: Predicted image tensor [B, C, H, W] in range [0, 1]
        target: Target image tensor [B, C, H, W] in range [0, 1]
        max_val: Maximum pixel value
    Returns:
        Average PSNR value
    """
    mse = torch.mean((pred - target) ** 2, dim=[1, 2, 3])
    psnr = 10 * torch.log10(max_val ** 2 / (mse + 1e-8))
    return psnr.mean().item()


def save_checkpoint(model, optimizer, scheduler, epoch, psnr, path):
    """Save model checkpoint."""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'psnr': psnr,
    }, path)
    print(f"Checkpoint saved: {path} (Epoch {epoch}, PSNR: {psnr:.4f})")


def load_checkpoint(model, path, optimizer=None, scheduler=None):
    """Load model checkpoint."""
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    print(f"Checkpoint loaded: {path} (Epoch {checkpoint['epoch']}, PSNR: {checkpoint.get('psnr', 'N/A')})")
    return checkpoint.get('epoch', 0)


class AverageMeter:
    """Computes and stores the average and current value."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class CharbonnierLoss(torch.nn.Module):
    """Charbonnier Loss (L1 variant) - better for image restoration than MSE."""
    def __init__(self, eps=1e-3):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps

    def forward(self, x, y):
        diff = x - y
        loss = torch.mean(torch.sqrt(diff * diff + self.eps * self.eps))
        return loss
