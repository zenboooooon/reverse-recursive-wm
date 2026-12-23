"""Single-image inference for the frozen V-JEPA 2.1 ViT-B used by InJepa.

Reference backbones.vjepa2_1_vit_base_384 and evals.hub.preprocessor at
facebookresearch/vjepa2@204698b45b3712590f06245fbfba32d3be539812.
The official checkpoint supplies every weight. No video or predictor is needed.
"""
import argparse
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .data import digest

URL = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt"
SHA256 = "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d"


def verify(path: Path):
    if digest(path) != SHA256:
        raise ValueError(f"V-JEPA 2.1 ViT-B checkpoint SHA-256 mismatch: {path}")


def fetch(path: Path):
    """Download only when explicitly invoked. Never overwrite a different asset."""
    if path.exists():
        verify(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as tmp:
        with urlopen(URL, timeout=120) as response:
            shutil.copyfileobj(response, tmp, length=1024 * 1024)
        tmp.flush()
        verify(Path(tmp.name))
        os.link(tmp.name, path)


def _preprocess(images: Tensor) -> Tensor:
    """Reproduce torchvision's bilinear resize on RGB uint8, then center crop."""
    if images.shape[-3] != 3 or images.shape[-1] != images.shape[-2]:
        raise ValueError("Expected square RGB observations")
    x = (images.float() * 255).round()
    x = F.interpolate(x, size=(438, 438), mode="bilinear", align_corners=False, antialias=True)
    x = x[:, :, 27:411, 27:411].round().clamp(0, 255) / 255
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    return ((x - mean) / std).unsqueeze(2)


class FrozenImageEncoder(nn.Module):
    """Apply the official EMA image tokenizer and all 12 ViT blocks in float32.

    The source file is SHA-pinned and the frozen tensors are nonpersistent
    buffers, so training checkpoints contain just the trainable world model.
    """
    def __init__(self, path: Path):
        super().__init__()
        verify(path)
        raw = torch.load(path, weights_only=True, map_location="cpu", mmap=True)["ema_encoder"]
        prefix = "module.backbone."
        for name, value in raw.items():
            if not name.startswith(prefix):
                raise ValueError(f"Unexpected V-JEPA weight {name}")
            key = name[len(prefix):]
            if key.startswith(("blocks.", "img_mod_embed", "patch_embed_img.", "norms_block.3.")):
                self.register_buffer(key.replace(".", "_"), value, persistent=False)

        # Per head: 20 temporal coordinates (zero time), 20 row, 20 column,
        # and 4 without RoPE. The 24×24 grid spans the pretrained 16×16 grid.
        coord = torch.arange(24) * 15 / 23
        positions = torch.stack(torch.meshgrid(coord, coord, indexing="ij"), -1).reshape(576, 2)
        omega = 1 / 10000 ** (torch.arange(10) / 10)
        phase = (positions[..., None] * omega).flatten(1).repeat_interleave(2, -1)
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)
        self.eval()

    def _rotate(self, x):
        mid = x[..., 20:60]
        u, v = mid.unflatten(-1, (20, 2)).unbind(-1)
        ortho = torch.stack((-v, u), -1).flatten(-2)
        return torch.cat((x[..., :20], mid * self.cos + ortho * self.sin, x[..., 60:]), -1)

    def _encode(self, images):
        def pair(key):
            return getattr(self, key + "_weight"), getattr(self, key + "_bias")

        x = F.conv3d(_preprocess(images), *pair("patch_embed_img_proj"), stride=(1, 16, 16))
        x = x.flatten(2).transpose(1, 2) + self.img_mod_embed
        for i in range(12):
            base = f"blocks_{i}_"
            y = F.layer_norm(x, (768,), *pair(base + "norm1"), eps=1e-6)
            qkv = F.linear(y, *pair(base + "attn_qkv"))
            q, k, v = qkv.view(len(x), 576, 3, 12, 64).permute(2, 0, 3, 1, 4)
            attn = F.scaled_dot_product_attention(self._rotate(q), self._rotate(k), v)
            x = x + F.linear(attn.transpose(1, 2).flatten(2), *pair(base + "attn_proj"))
            y = F.layer_norm(x, (768,), *pair(base + "norm2"), eps=1e-6)
            y = F.gelu(F.linear(y, *pair(base + "mlp_fc1")))
            x = x + F.linear(y, *pair(base + "mlp_fc2"))
        return F.layer_norm(x, (768,), *pair("norms_block_3"), eps=1e-6)

    @torch.no_grad()
    def forward(self, images: Tensor):
        with torch.autocast(images.device.type, enabled=False):
            frames = images.reshape(-1, *images.shape[-3:])
            grids = torch.cat([self._encode(x) for x in frames.split(16)])
            return grids.reshape(*images.shape[:-3], 576, 768)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch or verify the official V-JEPA 2.1 ViT-B weights")
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    fetch(args.file)
    print(SHA256, args.file)
