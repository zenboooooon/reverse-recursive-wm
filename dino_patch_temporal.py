"""Frozen DINOv2 ViT-S/14 patch features for the MAP01 four-frame encoder."""

import torch
from torch import nn
from torch.nn import functional as F


class _DinoBlock(nn.Module):
    """ViT-S/14 inference block with Meta's pretrained state-dict layout."""

    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(384, eps=1e-6)
        self.attn = nn.ModuleDict({"qkv": nn.Linear(384, 3 * 384), "proj": nn.Linear(384, 384)})
        self.ls1 = nn.ParameterDict({"gamma": nn.Parameter(torch.ones(384))})
        self.norm2 = nn.LayerNorm(384, eps=1e-6)
        self.mlp = nn.ModuleDict({"fc1": nn.Linear(384, 1536), "fc2": nn.Linear(1536, 384)})
        self.ls2 = nn.ParameterDict({"gamma": nn.Parameter(torch.ones(384))})

    def forward(self, tokens):
        batch, count, width = tokens.shape
        projected = self.attn.qkv(self.norm1(tokens)).reshape(batch, count, 3, 6, 64)
        query, key, value = projected.permute(2, 0, 3, 1, 4).unbind()
        mixed = F.scaled_dot_product_attention(query, key, value)
        mixed = mixed.transpose(1, 2).reshape(batch, count, width)
        tokens = tokens + self.ls1.gamma * self.attn.proj(mixed)
        hidden = F.gelu(self.mlp.fc1(self.norm2(tokens)))
        return tokens + self.ls2.gamma * self.mlp.fc2(hidden)


class _DinoSmall14(nn.Module):
    """PyTorch inference for Meta's dinov2_vits14 (without register tokens)."""

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.ModuleDict({"proj": nn.Conv2d(3, 384, kernel_size=14, stride=14)})
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 384))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + 37 * 37, 384))
        self.mask_token = nn.Parameter(torch.zeros(1, 384))  # Included in Meta checkpoints.
        self.blocks = nn.ModuleList(_DinoBlock() for _ in range(12))
        self.norm = nn.LayerNorm(384, eps=1e-6)
