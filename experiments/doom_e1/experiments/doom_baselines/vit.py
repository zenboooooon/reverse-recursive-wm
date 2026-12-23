"""Per-image ViT-Tiny and CLS projector used by the LeWM and ActSWM profiles.

Independent PyTorch implementation of the architectures specified in:
https://github.com/lucas-maes/le-wm/blob/main/config/train/model/lewm.yaml
https://github.com/KeithBlackmore/ActSWM-/blob/main/model/build.py
"""
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def projector(dim: int) -> nn.Module:
    """Independent copies for the image encoder and the dynamics predictor."""
    return nn.Sequential(nn.Linear(dim, 2048), nn.BatchNorm1d(2048), nn.GELU(), nn.Linear(2048, dim))


class TinyViT(nn.Module):
    """ViT from scratch. Each input image has its own CLS and position tokens."""

    def __init__(self, size: int, patch: int):
        super().__init__()
        self.size = size
        dim = 192
        self.patch = nn.Conv2d(3, dim, patch, stride=patch)
        self.cls = nn.Parameter(torch.empty(1, 1, dim))
        self.position = nn.Parameter(torch.empty(1, 1 + (size // patch) ** 2, dim))
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(dim, 3, 4 * dim, dropout=0., activation="gelu",
                                       layer_norm_eps=1e-12, batch_first=True, norm_first=True)
            for _ in range(12)
        )
        self.norm = nn.LayerNorm(dim, eps=1e-12)
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Conv2d)):
                nn.init.normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.MultiheadAttention):
                nn.init.normal_(layer.in_proj_weight, std=0.02)
                nn.init.zeros_(layer.in_proj_bias)
        nn.init.normal_(self.position, std=0.02)
        nn.init.normal_(self.cls, std=0.02)
        self.project = projector(dim)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, images: Tensor) -> Tensor:
        pixels = images.reshape(-1, *images.shape[-3:])
        if pixels.shape[-2:] != (self.size, self.size):
            pixels = F.interpolate(pixels.float(), size=(self.size, self.size),
                                   mode="bilinear", align_corners=False)
        patches = self.patch((pixels - self.mean) / self.std).flatten(2).transpose(1, 2)
        x = torch.cat((self.cls.expand(len(patches), -1, -1), patches), 1) + self.position
        for block in self.blocks:
            # The Doom schedule can hold 32 × 14 frames. Recompute activations
            # only in the deterministic ViT, never in a BatchNorm projector.
            if self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False, preserve_rng_state=False)
            else:
                x = block(x)
        z = self.project(self.norm(x[:, 0]))
        return z.reshape(*images.shape[:-3], -1)
