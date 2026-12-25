"""Spatial ViT and temporal encoder for a four-frame RGBD history."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ModelConfig:
    image_size: int = 96
    channels: int = 4
    patch_size: int = 8
    width: int = 128
    spatial_layers: int = 4
    temporal_layers: int = 2
    heads: int = 4
    mlp_ratio: int = 4
    history_images: int = 4
    history_actions: int = 3
    action_size: int = 5


class SpatialViT(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.image_size % config.patch_size:
            raise ValueError("image size must be divisible by patch size")
        self.config = config
        patch_count = (config.image_size // config.patch_size) ** 2
        self.patch_embed = nn.Conv2d(
            config.channels, config.width, config.patch_size, stride=config.patch_size
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, config.width))
        self.position = nn.Parameter(torch.zeros(1, patch_count + 1, config.width))
        layer = nn.TransformerEncoderLayer(
            d_model=config.width,
            nhead=config.heads,
            dim_feedforward=config.width * config.mlp_ratio,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer, num_layers=config.spatial_layers, enable_nested_tensor=False
        )
        self.output_norm = nn.LayerNorm(config.width)
        nn.init.normal_(self.cls, std=0.02)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, images: Tensor) -> Tensor:
        expected = (self.config.channels, self.config.image_size, self.config.image_size)
        if images.ndim != 4 or tuple(images.shape[1:]) != expected:
            raise ValueError(f"expected (N, {expected}), got {tuple(images.shape)}")
        patches = self.patch_embed(images).flatten(2).transpose(1, 2)
        cls = self.cls.expand(images.shape[0], -1, -1)
        tokens = torch.cat((cls, patches), dim=1) + self.position
        return self.output_norm(self.blocks(tokens)[:, 0])
