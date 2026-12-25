"""Frozen DINOv2-S/14 RGB + aligned sensor patches, retaining C4.fuse."""

import hashlib
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from dino_patch_temporal import _DinoSmall14

D = Path("runs/axes_dino")
WEIGHTS = Path("data/weights/dinov2_vits14_pretrain.pth")
SHA = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"


class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        with WEIGHTS.open("rb") as fp:
            assert hashlib.file_digest(fp, "sha256").hexdigest() == SHA
        self.dino = _DinoSmall14()
        self.dino.load_state_dict(torch.load(WEIGHTS, weights_only=True, map_location="cpu"))
        self.dino.eval().requires_grad_(False)
        self.patch_embed = nn.Conv2d(2, 512, 12, 12, bias=False)
        self.project = nn.Linear(384, 512)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        self.dino.eval()
        return self

    @torch.no_grad()
    def rgb(self, f):
        d = self.dino
        x = F.interpolate(f, size=224, mode="bilinear", align_corners=False)
        p = d.patch_embed.proj((x - self.mean) / self.std).flatten(2).transpose(1, 2)
        pos = F.interpolate(
            d.pos_embed[:, 1:].reshape(1, 37, 37, 384).permute(0, 3, 1, 2),
            scale_factor=16.1 / 37,
            mode="bicubic",
            align_corners=False,
            recompute_scale_factor=False,
        )
        pos = pos.flatten(2).transpose(1, 2)
        x = torch.cat(((d.cls_token + d.pos_embed[:, :1]).expand(len(p), -1, -1), p + pos), 1)
        for block in d.blocks:
            x = block(x)
        return d.norm(x[:, 1:])

    def forward(self, f):
        if self.patch_embed is None:
            return self.project(self.rgb(f[:, :3].float() / 255))
        x = f.float() / 255
        visual = self.rgb(x[:, :3])
        return self.project(visual) + self.patch_embed(x[:, 3:]).flatten(2).transpose(1, 2)


def visual(self, f):
    return self.vit(f)


def install(e, *, rgb_only=False):
    e.vit = Vision().to(e.q.device)
    # Remove after initialization to preserve the baseline RGB projection seed.
    if rgb_only:
        e.vit.patch_embed = None
    e.visual = MethodType(visual, e)
