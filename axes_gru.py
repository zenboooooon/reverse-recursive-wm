import torch.nn.functional as F
from torch import nn


class Dynamics(nn.Module):
    def __init__(self, tics=4):
        super().__init__()
        self.init = nn.Linear(256, 256)
        self.gru = nn.GRUCell(256 + 4 * tics, 256)
        self.direction = nn.Linear(256, 256)
        self.endpoint = nn.Sequential(
            nn.Linear(256, 384), nn.GELU(), nn.Linear(384, 256), nn.LayerNorm(256)
        )


def direction(v, z):
    delta = z[:, 1:] - z[:, :-1]
    w = (delta.norm(dim=-1) / 0.25).clamp_max(1)
    return ((1 - (v * F.normalize(delta, dim=-1)).sum(-1)) * w).mean()
