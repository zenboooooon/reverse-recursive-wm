import torch
from torch import nn

import encoder as ENC


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))


class Model(nn.Module):
    def __init__(self, kind, values=None):
        super().__init__()
        self.kind = kind
        cfg = ENC.ModelConfig(
            image_size=192,
            channels=5,
            patch_size=12,
            width=512,
            spatial_layers=2,
            temporal_layers=2,
            history_actions=0,
        )
        self.vit = ENC.SpatialViT(cfg)
        vs = values
        self.sizes = [len(v) for v in vs]
        for i, v in enumerate(vs):
            self.register_buffer("v" + str(i), torch.tensor(v))
        self.register_buffer("mask", torch.block_diag(*[torch.ones(1, n) for n in (128, 128, 256)]))
        self.time = mlp(512, 256, 10)
        self.idm = mlp(1536, 384, 4 * sum(self.sizes))
        self.dyn = mlp(528, 384, 512)
        if kind == "C":
            self.q = nn.Parameter(torch.randn(1, 3, 512) * 0.02)
            self.pos = nn.Parameter(torch.randn(1, 4, 1, 512) * 0.02)
            self.cross = nn.MultiheadAttention(512, 4, batch_first=True)
            self.action = mlp(64, 128, 1024)
            self.out = nn.ModuleList([mlp(512, 512, n) for n in [128, 128, 256]])
        else:
            raise ValueError("Only C4 is used in this comparison")


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)
