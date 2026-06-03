"""
Finetuning script for PromptIR + MoE.

Strategy:
  Phase 1: Freeze backbone, train only MoE head (warm-up)
  Phase 2: Unfreeze backbone, finetune everything with lower LR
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

from model_moe import PromptIR_MoE
from dataset import ImageRestorationDataset, ImageRestorationValDataset
from utils import (set_seed, calc_psnr, save_checkpoint, load_checkpoint,
                   AverageMeter, CharbonnierLoss)


def parse_args():
    parser = argparse.ArgumentParser(description='Finetune PromptIR + MoE')
    parser.add_argument('--data_dir', type=str, default='./data/train')
    parser.add_argument('--save_dir', type=str, default='./checkpoints_moe')
    parser.add_argument('--pretrained', type=str, default='./checkpoints/best_model.pth',
                        help='Path to pretrained PromptIR checkpoint')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--patch_size', type=int, default=128)
    # Phase 1: frozen backbone
    parser.add_argument('--phase1_epochs', type=int, default=20,
                        help='Epochs with frozen backbone (train MoE only)')
    parser.add_argument('--phase1_lr', type=float, default=1e-3,
                        help='LR for MoE head warm-up')
    # Phase 2: full finetuning
    parser.add_argument('--phase2_epochs', type=int, default=80,
                        help='Epochs for full finetuning')
    parser.add_argument('--phase2_lr_backbone', type=float, default=5e-5,
                        help='LR for backbone during finetuning')
    parser.add_argument('--phase2_lr_moe', type=float, default=3e-4,
                        help='LR for MoE head during finetuning')
    parser.add_argument('--min_lr', type=float, default=1e-6)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--val_split', type=float, default=0.1)
    parser.add_argument('--dim', type=int, default=48)
    parser.add_argument('--prompt_len', type=int, default=5)
    parser.add_argument('--num_experts', type=int, default=4)
    parser.add_argument('--gpus', type=str, default='0,1')
    parser.add_argument('--grad_clip', type=float, default=0.01)
    parser.add_argument('--resume', type=str, default=None)
    return parser.parse_args()


def train_one_epoch(model, dataloader, criterion, optimizer, device, grad_clip=0.01):
    model.train()
    loss_meter = AverageMeter()
    psnr_meter = AverageMeter()

    for degraded, clean, _ in dataloader:
        degraded = degraded.to(device)
        clean = clean.to(device)

        optimizer.zero_grad()
        restored = model(degraded)
        loss = criterion(restored, clean)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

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
    epochs = range(1, len(history['train_loss']) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(epochs, history['train_loss'], label='Train Loss', color='blue')
    axes[0].plot(epochs, history['val_loss'], label='Val Loss', color='red')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training / Validation Loss')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, history['train_psnr'], label='Train PSNR', color='blue')
    axes[1].plot(epochs, history['val_psnr'], label='Val PSNR', color='red')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('PSNR (dB)')
    axes[1].set_title('Training / Validation PSNR')
    axes[1].legend()
    axes[1].grid(True)

    axes[2].plot(epochs, history['lr'], color='green')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Learning Rate')
    axes[2].set_title('Learning Rate Schedule')
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'finetune_curves.png'), dpi=150)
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
        data_dir=args.data_dir, patch_size=args.patch_size, augment=True)
    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # Model
    model = PromptIR_MoE(
        dim=args.dim,
        num_blocks=[4, 6, 6, 8],
        num_refinement_blocks=4,
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type='WithBias',
        prompt_len=args.prompt_len,
        prompt_size=args.patch_size // 2,
        num_experts=args.num_experts,
    )

    # Load pretrained backbone
    model.load_backbone_weights(args.pretrained)
    model = model.to(device)

    if len(gpu_ids) > 1 and torch.cuda.device_count() >= len(gpu_ids):
        model = nn.DataParallel(model, device_ids=gpu_ids)
        print(f"Using DataParallel on GPUs: {gpu_ids}")

    total_params = sum(p.numel() for p in model.parameters())
    moe_params = sum(p.numel() for p in (model.module.moe_refinement if hasattr(model, 'module')
                     else model.moe_refinement).parameters())
    print(f"Total parameters: {total_params:,}")
    print(f"MoE parameters: {moe_params:,}")

    criterion = CharbonnierLoss().to(device)

    # CSV log
    csv_path = os.path.join(args.save_dir, 'finetune_log.csv')
    csv_file = open(csv_path, 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['epoch', 'phase', 'train_loss', 'train_psnr', 'val_loss', 'val_psnr', 'lr'])

    history = {'train_loss': [], 'train_psnr': [], 'val_loss': [], 'val_psnr': [], 'lr': []}
    best_psnr = 0
    global_epoch = 0

    # ===================== Phase 1: Frozen backbone, train MoE only =====================
    print("\n" + "=" * 60)
    print("Phase 1: Training MoE head only (backbone frozen)")
    print("=" * 60)

    inner = model.module if hasattr(model, 'module') else model
    inner.freeze_backbone()

    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                      lr=args.phase1_lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.phase1_epochs, eta_min=args.min_lr)

    for epoch in range(args.phase1_epochs):
        t0 = time.time()
        train_loss, train_psnr = train_one_epoch(
            model, train_loader, criterion, optimizer, device, args.grad_clip)
        val_loss, val_psnr = validate(model, val_loader, criterion, device)
        scheduler.step()
        global_epoch += 1

        lr = optimizer.param_groups[0]['lr']
        elapsed = time.time() - t0
        print(f"[P1] Epoch [{epoch+1}/{args.phase1_epochs}] "
              f"Train Loss: {train_loss:.4f} | Train PSNR: {train_psnr:.2f} dB | "
              f"Val Loss: {val_loss:.4f} | Val PSNR: {val_psnr:.2f} dB | "
              f"LR: {lr:.2e} | Time: {elapsed:.1f}s")

        history['train_loss'].append(train_loss)
        history['train_psnr'].append(train_psnr)
        history['val_loss'].append(val_loss)
        history['val_psnr'].append(val_psnr)
        history['lr'].append(lr)
        csv_writer.writerow([global_epoch, 'P1', train_loss, train_psnr, val_loss, val_psnr, lr])
        csv_file.flush()

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            save_checkpoint(model, optimizer, scheduler, global_epoch,
                            best_psnr, os.path.join(args.save_dir, 'best_model.pth'))

    # ===================== Phase 2: Full finetuning =====================
    print("\n" + "=" * 60)
    print("Phase 2: Full finetuning (backbone + MoE)")
    print("=" * 60)

    inner.unfreeze_backbone()

    # Different LR for backbone vs MoE
    backbone_params = list((model.module.backbone if hasattr(model, 'module')
                           else model.backbone).parameters())
    moe_params_list = list((model.module.moe_refinement if hasattr(model, 'module')
                           else model.moe_refinement).parameters())

    optimizer = AdamW([
        {'params': backbone_params, 'lr': args.phase2_lr_backbone},
        {'params': moe_params_list, 'lr': args.phase2_lr_moe},
    ], weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.phase2_epochs, eta_min=args.min_lr)

    for epoch in range(args.phase2_epochs):
        t0 = time.time()
        train_loss, train_psnr = train_one_epoch(
            model, train_loader, criterion, optimizer, device, args.grad_clip)
        val_loss, val_psnr = validate(model, val_loader, criterion, device)
        scheduler.step()
        global_epoch += 1

        lr_bb = optimizer.param_groups[0]['lr']
        lr_moe = optimizer.param_groups[1]['lr']
        elapsed = time.time() - t0
        print(f"[P2] Epoch [{epoch+1}/{args.phase2_epochs}] "
              f"Train Loss: {train_loss:.4f} | Train PSNR: {train_psnr:.2f} dB | "
              f"Val Loss: {val_loss:.4f} | Val PSNR: {val_psnr:.2f} dB | "
              f"LR_bb: {lr_bb:.2e} | LR_moe: {lr_moe:.2e} | Time: {elapsed:.1f}s")

        history['train_loss'].append(train_loss)
        history['train_psnr'].append(train_psnr)
        history['val_loss'].append(val_loss)
        history['val_psnr'].append(val_psnr)
        history['lr'].append(lr_bb)
        csv_writer.writerow([global_epoch, 'P2', train_loss, train_psnr, val_loss, val_psnr, lr_bb])
        csv_file.flush()

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            save_checkpoint(model, optimizer, scheduler, global_epoch,
                            best_psnr, os.path.join(args.save_dir, 'best_model.pth'))

        if (epoch + 1) % 20 == 0:
            save_checkpoint(model, optimizer, scheduler, global_epoch,
                            val_psnr, os.path.join(args.save_dir, f'epoch_{global_epoch}.pth'))

        if (epoch + 1) % 10 == 0 or epoch == args.phase2_epochs - 1:
            plot_curves(history, args.save_dir)

    csv_file.close()

    save_checkpoint(model, optimizer, scheduler, global_epoch,
                    val_psnr, os.path.join(args.save_dir, 'last_model.pth'))
    plot_curves(history, args.save_dir)
    print(f"\nFinetuning complete! Best PSNR: {best_psnr:.2f} dB")
    print(f"Curves saved to {args.save_dir}/")


if __name__ == '__main__':
    main()
