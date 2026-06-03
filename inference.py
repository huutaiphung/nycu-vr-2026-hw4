"""
Inference script for generating pred.npz submission file.
"""

import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from model import PromptIR
from model_moe import PromptIR_MoE
from dataset import ImageRestorationTestDataset


def parse_args():
    parser = argparse.ArgumentParser(description='Generate submission file (pred.npz)')
    parser.add_argument('--test_dir', type=str, default='./data/test',
                        help='Path to test data directory')
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/best_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--output', type=str, default='./pred.npz',
                        help='Output path for pred.npz')
    parser.add_argument('--dim', type=int, default=48,
                        help='Base dimension for PromptIR (must match training)')
    parser.add_argument('--prompt_len', type=int, default=5,
                        help='Number of prompts (must match training)')
    parser.add_argument('--prompt_size', type=int, default=96,
                        help='Prompt spatial size (must match training)')
    parser.add_argument('--tile_size', type=int, default=None,
                        help='If set, use tiled inference to avoid OOM')
    parser.add_argument('--tile_overlap', type=int, default=32,
                        help='Overlap between tiles')
    parser.add_argument('--moe', action='store_true',
                        help='Use PromptIR_MoE model instead of base PromptIR')
    parser.add_argument('--num_experts', type=int, default=4,
                        help='Number of MoE experts (only used with --moe)')
    return parser.parse_args()


def tiled_inference(model, img, tile_size, overlap, device):
    """
    Perform tiled inference for large images to avoid OOM.
    """
    _, _, h, w = img.shape
    stride = tile_size - overlap

    # Pad image if necessary
    pad_h = (stride - (h - tile_size) % stride) % stride if h > tile_size else tile_size - h
    pad_w = (stride - (w - tile_size) % stride) % stride if w > tile_size else tile_size - w
    img_padded = torch.nn.functional.pad(img, (0, pad_w, 0, pad_h), mode='reflect')
    _, _, ph, pw = img_padded.shape

    output = torch.zeros_like(img_padded)
    count = torch.zeros_like(img_padded)

    for i in range(0, ph - tile_size + 1, stride):
        for j in range(0, pw - tile_size + 1, stride):
            tile = img_padded[:, :, i:i + tile_size, j:j + tile_size].to(device)
            with torch.no_grad():
                restored_tile = model(tile)
            output[:, :, i:i + tile_size, j:j + tile_size] += restored_tile.cpu()
            count[:, :, i:i + tile_size, j:j + tile_size] += 1

    output = output / count
    output = output[:, :, :h, :w]
    return output


@torch.no_grad()
def main():
    args = parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    model_kwargs = dict(
        dim=args.dim,
        num_blocks=[4, 6, 6, 8],
        num_refinement_blocks=4,
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type='WithBias',
        prompt_len=args.prompt_len,
        prompt_size=args.prompt_size,
    )
    if args.moe:
        model = PromptIR_MoE(**model_kwargs, num_experts=args.num_experts).to(device)
    else:
        model = PromptIR(inp_channels=3, out_channels=3, **model_kwargs).to(device)

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Model loaded from: {args.checkpoint}")
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}, PSNR: {checkpoint.get('psnr', 'N/A')}")

    # Dataset
    test_dataset = ImageRestorationTestDataset(args.test_dir)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)

    # Inference
    results = {}
    for img, filename in test_loader:
        fname = filename[0]

        if args.tile_size:
            restored = tiled_inference(model, img, args.tile_size, args.tile_overlap, device)
        else:
            img = img.to(device)
            restored = model(img)

        # Clamp to [0, 1] and convert to uint8 [0, 255]
        restored = torch.clamp(restored, 0, 1)
        restored_np = (restored.squeeze(0).cpu().numpy() * 255).astype(np.uint8)

        # Shape: (3, H, W)
        results[fname] = restored_np
        print(f"  Processed: {fname} -> shape {restored_np.shape}")

    # Save as pred.npz
    np.savez(args.output, **results)
    print(f"\nSaved submission to: {args.output}")
    print(f"Total images: {len(results)}")

    # Verify
    verify = np.load(args.output)
    print(f"Verification - Keys: {len(verify.files)}, First key: {verify.files[0]}, "
          f"Shape: {verify[verify.files[0]].shape}, Dtype: {verify[verify.files[0]].dtype}")


if __name__ == '__main__':
    main()
