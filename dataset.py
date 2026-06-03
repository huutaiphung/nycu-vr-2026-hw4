"""
Dataset classes for Image Restoration (Rain + Snow degradation).
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF
import random


class ImageRestorationDataset(Dataset):
    """Dataset for training image restoration model."""

    def __init__(self, data_dir, patch_size=128, augment=True):
        """
        Args:
            data_dir: Path to data directory containing 'degraded/' and 'clean/' folders.
            patch_size: Size of random crops for training.
            augment: Whether to apply data augmentation.
        """
        self.data_dir = data_dir
        self.patch_size = patch_size
        self.augment = augment

        self.degraded_dir = os.path.join(data_dir, 'degraded')
        self.clean_dir = os.path.join(data_dir, 'clean')

        # Collect all degraded image filenames (filter non-image files)
        self.filenames = sorted([f for f in os.listdir(self.degraded_dir)
                                if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        print(f"Found {len(self.filenames)} training image pairs.")

    def __len__(self):
        return len(self.filenames)

    def _get_clean_filename(self, degraded_name):
        """Map degraded filename to clean filename.
        e.g., rain-1.png -> rain_clean-1.png, snow-1.png -> snow_clean-1.png
        """
        if degraded_name.startswith('rain-'):
            return degraded_name.replace('rain-', 'rain_clean-')
        elif degraded_name.startswith('snow-'):
            return degraded_name.replace('snow-', 'snow_clean-')
        else:
            raise ValueError(f"Unknown degradation type for: {degraded_name}")

    def __getitem__(self, idx):
        degraded_name = self.filenames[idx]
        clean_name = self._get_clean_filename(degraded_name)

        degraded_img = Image.open(os.path.join(self.degraded_dir, degraded_name)).convert('RGB')
        clean_img = Image.open(os.path.join(self.clean_dir, clean_name)).convert('RGB')

        # Convert to tensor [0, 1]
        degraded = TF.to_tensor(degraded_img)
        clean = TF.to_tensor(clean_img)

        # Random crop
        if self.patch_size is not None:
            _, h, w = degraded.shape
            if h >= self.patch_size and w >= self.patch_size:
                i = random.randint(0, h - self.patch_size)
                j = random.randint(0, w - self.patch_size)
                degraded = degraded[:, i:i + self.patch_size, j:j + self.patch_size]
                clean = clean[:, i:i + self.patch_size, j:j + self.patch_size]

        # Data augmentation
        if self.augment:
            # Random horizontal flip
            if random.random() > 0.5:
                degraded = TF.hflip(degraded)
                clean = TF.hflip(clean)
            # Random vertical flip
            if random.random() > 0.5:
                degraded = TF.vflip(degraded)
                clean = TF.vflip(clean)
            # Random rotation (0, 90, 180, 270)
            angle = random.choice([0, 90, 180, 270])
            if angle != 0:
                degraded = TF.rotate(degraded, angle)
                clean = TF.rotate(clean, angle)

        return degraded, clean, degraded_name


class ImageRestorationTestDataset(Dataset):
    """Dataset for test/inference."""

    def __init__(self, data_dir):
        """
        Args:
            data_dir: Path to test data directory containing 'degraded/' folder.
        """
        self.degraded_dir = os.path.join(data_dir, 'degraded')
        self.filenames = sorted([f for f in os.listdir(self.degraded_dir)
                                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))],
                                key=lambda x: int(os.path.splitext(x)[0]))
        print(f"Found {len(self.filenames)} test images.")

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        img = Image.open(os.path.join(self.degraded_dir, filename)).convert('RGB')
        img_tensor = TF.to_tensor(img)
        return img_tensor, filename


class ImageRestorationValDataset(Dataset):
    """Dataset for validation (no augmentation, no cropping)."""

    def __init__(self, data_dir, patch_size=None):
        """
        Args:
            data_dir: Path to data directory containing 'degraded/' and 'clean/' folders.
            patch_size: If set, use center crop for validation.
        """
        self.data_dir = data_dir
        self.patch_size = patch_size
        self.degraded_dir = os.path.join(data_dir, 'degraded')
        self.clean_dir = os.path.join(data_dir, 'clean')
        self.filenames = sorted([f for f in os.listdir(self.degraded_dir)
                                if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        print(f"Found {len(self.filenames)} validation image pairs.")

    def __len__(self):
        return len(self.filenames)

    def _get_clean_filename(self, degraded_name):
        if degraded_name.startswith('rain-'):
            return degraded_name.replace('rain-', 'rain_clean-')
        elif degraded_name.startswith('snow-'):
            return degraded_name.replace('snow-', 'snow_clean-')
        else:
            raise ValueError(f"Unknown degradation type for: {degraded_name}")

    def __getitem__(self, idx):
        degraded_name = self.filenames[idx]
        clean_name = self._get_clean_filename(degraded_name)

        degraded_img = Image.open(os.path.join(self.degraded_dir, degraded_name)).convert('RGB')
        clean_img = Image.open(os.path.join(self.clean_dir, clean_name)).convert('RGB')

        degraded = TF.to_tensor(degraded_img)
        clean = TF.to_tensor(clean_img)

        # Optional center crop for validation
        if self.patch_size is not None:
            _, h, w = degraded.shape
            if h >= self.patch_size and w >= self.patch_size:
                i = (h - self.patch_size) // 2
                j = (w - self.patch_size) // 2
                degraded = degraded[:, i:i + self.patch_size, j:j + self.patch_size]
                clean = clean[:, i:i + self.patch_size, j:j + self.patch_size]

        return degraded, clean, degraded_name
