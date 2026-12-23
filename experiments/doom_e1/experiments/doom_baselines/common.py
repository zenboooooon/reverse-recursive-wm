"""Shared Doom observation contract, native command codec and image backbone."""
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    channels: int = 3
    dim: int = 256
    horizon: int = 10
    history: int = 4
    heads: int = 4
    profile: str = "common"

    def __post_init__(self):
        if self.profile not in ("common", "paper"):
            raise ValueError("Expected profile common or paper")
        if self.profile == "paper" and self.channels != 3:
            raise ValueError("Published encoders expect RGB")
        if self.channels not in (3, 5) or self.history != 4 or self.horizon not in (5, 10):
            raise ValueError("Expected RGB or RGBDM, four past and five or ten future observations")
        if self.heads <= 0 or self.dim < 32 or self.dim % 8 or self.dim % self.heads:
            raise ValueError("dim must be at least 32 and divisible by 8 and heads")


@dataclass(frozen=True)
class Inputs:
    """Only these fields cross the planning boundary. The goal has no time axis."""
    frames: Tensor     # [B,4,C,Y,X] in [0,1]
    past: Tensor       # [B,4,36], commands leading INTO the corresponding frames
    goal: Tensor       # [B,C,Y,X]


@dataclass(frozen=True)
class Batch:
    inputs: Inputs
    future: Tensor     # [B,H,C,Y,X], includes the goal
    actions: Tensor    # [B,H,36]


@dataclass(frozen=True)
class Plan:
    actions: Tensor    # [B,K,H,36] executable v109 commands
    costs: Tensor      # [B,K] lower is better


def encode_actions(native: Tensor) -> Tensor:
    """Map [...,4 tics,4 fields] to [...,36]. Preserve the recorded yaw of longtics."""
    if native.shape[-2:] != (4, 4):
        raise ValueError("Each decision must contain four forward/side/turn/buttons commands")
    axes = native[..., :3].float()
    flags = native[..., 3:4].long()
    bits = (flags >> torch.arange(6, device=flags.device)) & 1
    return torch.cat((axes[..., :2] / 127, axes[..., 2:] / 32768, bits.float()), -1).flatten(-2)


def decode_actions(actions: Tensor) -> Tensor:
    """Project onto the classic demo wire grid, never producing the 0x80 end marker."""
    if actions.shape[-1] != 36:
        raise ValueError("Expected 36 action components")
    x = actions.float().unflatten(-1, (4, 9))
    move = (x[..., :2] * 127).round().clamp(-127, 127)
    yaw = (x[..., 2:3] * 128).round().clamp(-128, 127) * 256
    buttons = (x[..., 3:] >= .5).long()
    flags = (buttons << torch.arange(6, device=x.device)).sum(-1, keepdim=True)
    # Weapon selection is meaningful only when BT_CHANGE is pressed.
    flags = torch.where((flags & 4) != 0, flags, flags & 3)
    return torch.cat((move, yaw, flags), -1).int()


def quantize(actions: Tensor, straight_through: bool = False) -> Tensor:
    legal = encode_actions(decode_actions(actions))
    if straight_through:
        return legal + (actions - actions.detach())
    return legal


def pack_wire(actions: Tensor) -> list[bytes]:
    """One 160-byte little-endian v109 command stream per 10-decision candidate."""
    if actions.ndim != 3 or actions.shape[1:] != (10, 36):
        raise ValueError("Expected K complete 40-tic trajectories")
    commands = decode_actions(actions)
    commands[..., 2] //= 256
    raw = commands.to(device="cpu", dtype=torch.uint8).reshape(len(commands), 160).numpy()
    return [row.tobytes() for row in raw]


class Encoder(nn.Module):
    """Same randomly initialized per-frame CNN for all four Doom adaptations.

    Normalization never mixes examples or time steps. Retain a spatial grid for pose.
    """
    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.dim
        channels = [cfg.channels, 32, 64, 96, d]
        layers = []
        for i, (cin, cout) in enumerate(zip(channels, channels[1:])):
            layers.extend([
                nn.Conv2d(cin, cout, 5 if i == 0 else 3, 4 if i == 0 else 2,
                          2 if i == 0 else 1, bias=False),
                nn.GroupNorm(8, cout), nn.SiLU(),
            ])
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
                                 nn.Linear(9*d, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))

    def forward(self, images: Tensor) -> Tensor:
        return self.net(images.reshape(-1, *images.shape[-3:])).reshape(*images.shape[:-3], -1)


def sigreg(z: Tensor, *, projections: int = 512, two_sided: bool = False, by_time: bool = False) -> Tensor:
    """Epps–Pulley statistic averaged across random projections, in float32."""
    with torch.autocast(z.device.type, enabled=False):
        values = z.float() if by_time else z.float().reshape(-1, z.size(-1))
        directions = F.normalize(torch.randn(z.size(-1), projections, device=z.device), dim=0)
        t = torch.linspace(0, 3, 17, device=z.device)
        normal = (-t.square() / 2).exp()
        phase = (values @ directions).unsqueeze(-1) * t
        error = (phase.cos().mean(0) - normal).square() + phase.sin().mean(0).square()
        return (2 if two_sided else 1) * len(values) * torch.trapezoid(error * normal, t).mean()
