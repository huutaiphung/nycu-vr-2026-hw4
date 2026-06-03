"""
PromptIR with Mixture of Experts (MoE) refinement head.

Adds a lightweight MoE module after the PromptIR decoder's refinement stage.
Each expert specializes in a different degradation pattern. A gating network
routes features to the appropriate experts based on the input content.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from model import PromptIR


class ExpertBlock(nn.Module):
    """A lightweight convolutional expert."""
    def __init__(self, dim, reduction=4):
        super(ExpertBlock, self).__init__()
        mid = dim // reduction
        self.net = nn.Sequential(
            nn.Conv2d(dim, mid, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(mid, mid, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(mid, dim, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x):
        return self.net(x)


class GatingNetwork(nn.Module):
    """Content-aware gating that produces per-pixel expert weights."""
    def __init__(self, dim, num_experts):
        super(GatingNetwork, self).__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dim, num_experts * 2),
            nn.GELU(),
            nn.Linear(num_experts * 2, num_experts),
        )

    def forward(self, x):
        # x: (B, C, H, W) -> weights: (B, num_experts)
        weights = self.gate(x)
        weights = F.softmax(weights, dim=-1)
        return weights


class MoERefinement(nn.Module):
    """Mixture of Experts refinement module."""
    def __init__(self, dim, num_experts=4, reduction=4):
        super(MoERefinement, self).__init__()
        self.num_experts = num_experts
        self.experts = nn.ModuleList([
            ExpertBlock(dim, reduction) for _ in range(num_experts)
        ])
        self.gate = GatingNetwork(dim, num_experts)

    def forward(self, x):
        # Get gating weights: (B, num_experts)
        weights = self.gate(x)

        # Run all experts
        expert_outputs = [expert(x) for expert in self.experts]
        # Stack: (B, num_experts, C, H, W)
        expert_outputs = torch.stack(expert_outputs, dim=1)

        # Weighted sum: (B, num_experts, 1, 1, 1) * (B, num_experts, C, H, W)
        weights = weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        out = (weights * expert_outputs).sum(dim=1)

        # Residual connection
        return x + out


class PromptIR_MoE(nn.Module):
    """
    PromptIR backbone + MoE refinement head.

    The PromptIR backbone can be loaded from pretrained weights.
    The MoE head is initialized fresh and finetuned on top.
    """
    def __init__(self,
                 inp_channels=3,
                 out_channels=3,
                 dim=48,
                 num_blocks=[4, 6, 6, 8],
                 num_refinement_blocks=4,
                 heads=[1, 2, 4, 8],
                 ffn_expansion_factor=2.66,
                 bias=False,
                 LayerNorm_type='WithBias',
                 prompt_len=5,
                 prompt_size=64,
                 num_experts=4,
                 expert_reduction=4):
        super(PromptIR_MoE, self).__init__()

        # PromptIR backbone
        self.backbone = PromptIR(
            inp_channels=inp_channels,
            out_channels=out_channels,
            dim=dim,
            num_blocks=num_blocks,
            num_refinement_blocks=num_refinement_blocks,
            heads=heads,
            ffn_expansion_factor=ffn_expansion_factor,
            bias=bias,
            LayerNorm_type=LayerNorm_type,
            prompt_len=prompt_len,
            prompt_size=prompt_size,
        )

        # MoE refinement operates on the output image (3 channels)
        self.moe_refinement = MoERefinement(
            dim=out_channels,
            num_experts=num_experts,
            reduction=1,  # no reduction for 3-channel input
        )

    def forward(self, inp_img):
        # PromptIR backbone produces restored image (residual learning: output + inp_img)
        restored = self.backbone(inp_img)

        # MoE further refines the restored image
        refined = self.moe_refinement(restored)

        return refined

    def load_backbone_weights(self, checkpoint_path):
        """Load pretrained PromptIR backbone weights."""
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        state_dict = checkpoint['model_state_dict']
        self.backbone.load_state_dict(state_dict)
        print(f"Loaded backbone weights from: {checkpoint_path}")
        print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}, PSNR: {checkpoint.get('psnr', 'N/A')}")

    def freeze_backbone(self):
        """Freeze backbone parameters (only train MoE head)."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        frozen = sum(1 for p in self.backbone.parameters() if not p.requires_grad)
        print(f"Froze {frozen} backbone parameters")

    def unfreeze_backbone(self):
        """Unfreeze backbone for full finetuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("Unfroze all backbone parameters")
