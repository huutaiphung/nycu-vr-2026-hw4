"""
Training script for PromptIR Image Restoration.
"""

import os
import argparse
import csv
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from model import PromptIR
from dataset import ImageRestorationDataset, ImageRestorationValDataset
from utils import (set_seed, calc_psnr, save_checkpoint, load_checkpoint,
                   AverageMeter, CharbonnierLoss)


def parse_args():
    parser = argparse.ArgumentParser(description='Train PromptIR for Image Restoration')
    parser.add_argument('--data_dir', type=str, default='./data/train',
                        help='Path to training data directory')
    parser.add_argument('--val_dir', type=str, default=None,
                        help='Path to validation data directory (if separate)')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Training batch size')
    parser.add_argument('--patch_size', type=int, default=128,
                        help='Training patch size')
    parser.add_argument('--epochs', type=int, default=200,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=3e-4,
                        help='Initial learning rate')
    parser.add_argument('--min_lr', type=float, default=1e-6,
                        help='Minimum learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay')
    parser.add_argument('--num_workers', type=int, default=8,
                        help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--val_split', type=float, default=0.1,
                        help='Validation split ratio if no separate val set')
    parser.add_argument('--dim', type=int, default=48,
                        help='Base dimension for PromptIR')
    parser.add_argument('--prompt_len', type=int, default=5,
                        help='Number of prompts')
    parser.add_argument('--gpus', type=str, default='0,1',
                        help='GPU ids to use (e.g., 0,1)')
    parser.add_argument('--grad_clip', type=float, default=0.01,
                        help='Gradient clipping max norm')
    return parser.parse_args()


def train_one_epoch(model, dataloader, criterion, optimizer, device, grad_clip=0.01):
    model.train()
    loss_meter = AverageMeter()
    psnr_meter = AverageMeter()

    for batch_idx, (degraded, clean, _) in enumerate(dataloader):
        degraded = degraded.to(device)
        clean = clean.to(device)

        optimizer.zero_grad()
        restored = model(degraded)
        loss = criterion(restored, clean)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        # Clamp for PSNR calculation
        restored_clamped = torch.clamp(restored, 0, 1)
        psnr = calc_psnr(restored_clamped, clean)

        loss_meter.update(loss.item(), degraded.size(0))
        psnr_meter.update(psnr, degraded.size(0))

    return loss_meter.avg, psnr_meter.avg


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    model.eval()
    loss_meter = AverageMeter()
    psnr_meter = AverageMeter()

    for degraded, clean, _ in dataloader:
        degraded = degraded.to(device)
        clean = clean.to(device)

        restored = model(degraded)
        loss = criterion(restored, clean)

        restored_clamped = torch.clamp(restored, 0, 1)
        psnr = calc_psnr(restored_clamped, clean)

        loss_meter.update(loss.item(), degraded.size(0))
        psnr_meter.update(psnr, degraded.size(0))

    return loss_meter.avg, psnr_meter.avg


def plot_curves(history, save_dir):
    """Plot and save training/validation curves."""
    epochs = range(1, len(history['train_loss']) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss curve
    axes[0].plot(epochs, history['train_loss'], label='Train Loss', color='blue')
    axes[0].plot(epochs, history['val_loss'], label='Val Loss', color='red')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training / Validation Loss')
    axes[0].legend()
    axes[0].grid(True)

    # PSNR curve
    axes[1].plot(epochs, history['train_psnr'], label='Train PSNR', color='blue')
    axes[1].plot(epochs, history['val_psnr'], label='Val PSNR', color='red')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('PSNR (dB)')
    axes[1].set_title('Training / Validation PSNR')
    axes[1].legend()
    axes[1].grid(True)

    # Learning rate curve
    axes[2].plot(epochs, history['lr'], color='green')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Learning Rate')
    axes[2].set_title('Learning Rate Schedule')
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=150)
    plt.close()


def main():
    args = parse_args()
    set_seed(args.seed)

    os.makedirs(args.save_dir, exist_ok=True)

    # Multi-GPU setup
    gpu_ids = [int(g) for g in args.gpus.split(',')]
    device = torch.device(f'cuda:{gpu_ids[0]}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}, GPUs: {gpu_ids}")

    # Dataset
    full_dataset = ImageRestorationDataset(
        data_dir=args.data_dir,
        patch_size=args.patch_size,
        augment=True
    )

    if args.val_dir:
        train_dataset = full_dataset
        val_dataset = ImageRestorationValDataset(args.val_dir, patch_size=args.patch_size)
    else:
        val_size = int(len(full_dataset) * args.val_split)
        train_size = len(full_dataset) - val_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # Model
    model = PromptIR(
        inp_channels=3,
        out_channels=3,
        dim=args.dim,
        num_blocks=[4, 6, 6, 8],
        num_refinement_blocks=4,
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type='WithBias',
        prompt_len=args.prompt_len,
        prompt_size=args.patch_size // 2
    ).to(device)

    if len(gpu_ids) > 1 and torch.cuda.device_count() >= len(gpu_ids):
        model = nn.DataParallel(model, device_ids=gpu_ids)
        print(f"Using DataParallel on GPUs: {gpu_ids}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Loss, Optimizer, Scheduler
    criterion = CharbonnierLoss().to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                      betas=(0.9, 0.999))
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)

    # Resume
    start_epoch = 0
    best_psnr = 0
    if args.resume and os.path.isfile(args.resume):
        start_epoch = load_checkpoint(model, args.resume, optimizer, scheduler)
        start_epoch += 1

    # CSV log
    csv_path = os.path.join(args.save_dir, 'training_log.csv')
    csv_file = open(csv_path, 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['epoch', 'train_loss', 'train_psnr', 'val_loss', 'val_psnr', 'lr'])

    # Training loop
    history = {'train_loss': [], 'train_psnr': [], 'val_loss': [], 'val_psnr': [], 'lr': []}
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_loss, train_psnr = train_one_epoch(model, train_loader, criterion, optimizer, device, args.grad_clip)
        val_loss, val_psnr = validate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]['lr']
        print(f"Epoch [{epoch+1}/{args.epochs}] "
              f"Train Loss: {train_loss:.4f} | Train PSNR: {train_psnr:.2f} dB | "
              f"Val Loss: {val_loss:.4f} | Val PSNR: {val_psnr:.2f} dB | "
              f"LR: {lr:.2e} | Time: {elapsed:.1f}s")

        # Record history
        history['train_loss'].append(train_loss)
        history['train_psnr'].append(train_psnr)
        history['val_loss'].append(val_loss)
        history['val_psnr'].append(val_psnr)
        history['lr'].append(lr)
        csv_writer.writerow([epoch + 1, train_loss, train_psnr, val_loss, val_psnr, lr])
        csv_file.flush()

        # Save best model
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            save_checkpoint(model, optimizer, scheduler, epoch,
                            best_psnr, os.path.join(args.save_dir, 'best_model.pth'))

        # Save periodic checkpoint
        if (epoch + 1) % 20 == 0:
            save_checkpoint(model, optimizer, scheduler, epoch,
                            val_psnr, os.path.join(args.save_dir, f'epoch_{epoch+1}.pth'))

        # Plot curves every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            plot_curves(history, args.save_dir)

    csv_file.close()

    # Save final model
    save_checkpoint(model, optimizer, scheduler, args.epochs - 1,
                    val_psnr, os.path.join(args.save_dir, 'last_model.pth'))
    plot_curves(history, args.save_dir)
    print(f"\nTraining complete! Best PSNR: {best_psnr:.2f} dB")
    print(f"Training curves saved to {args.save_dir}/")


if __name__ == '__main__':
    main()
