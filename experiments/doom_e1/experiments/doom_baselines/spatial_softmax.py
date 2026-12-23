"""LeWAM visual encoder for the paper profile, without a torchvision dependency.

Based on Fu et al., Appendix A, and the public MinghaoFu/lewam encoder at
e527ec18588402ba49efa5408c35c104d5251f39. Input is the common Doom RGB field
of view. Resizing, augmentation and projection are specific to this model.
"""
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class _Residual(nn.Module):
    """ResNet-18 basic block with sixteen-group normalization."""

    def __init__(self, inputs: int, channels: int, stride: int):
        super().__init__()
        self.path = nn.Sequential(
            nn.Conv2d(inputs, channels, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(16, channels), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(16, channels),
        )
        self.skip = nn.Identity() if inputs == channels and stride == 1 else nn.Sequential(
            nn.Conv2d(inputs, channels, 1, stride=stride, bias=False), nn.GroupNorm(16, channels)
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.skip(x) + self.path(x))


def spatial_softmax(maps: Tensor) -> Tensor:
    """Expected positions in [-1,1], concatenating all x values then all y values."""
    h, w = maps.shape[-2:]
    p = maps.float().flatten(-2).softmax(-1).unflatten(-1, (h, w))
    x = torch.linspace(-1, 1, w, device=p.device)
    y = torch.linspace(-1, 1, h, device=p.device)
    return torch.cat(((p.sum(-2) * x).sum(-1), (p.sum(-1) * y).sum(-1)), dim=-1)


class ResNetKeypoints(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[:, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[:, None, None])
        layers = [
            nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
            nn.GroupNorm(16, 64), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        ]
        inputs = 64
        for channels in (64, 128, 256, 512):
            layers.extend((_Residual(inputs, channels, 1 if channels == inputs else 2),
                           _Residual(channels, channels, 1)))
            inputs = channels
        self.trunk = nn.Sequential(*layers)
        for layer in self.trunk.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
        self.keypoints = nn.Conv2d(512, 32, 1)
        self.projector = nn.Sequential(nn.Linear(64, 384), nn.BatchNorm1d(384),
                                       nn.GELU(), nn.Linear(384, 192))

    def _preprocess(self, x: Tensor) -> Tensor:
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
        if self.training:
            # Independent offsets for each history, target and goal image.
            top, left = torch.randint(23, (2, len(x)), device=x.device)
            views = x.unfold(2, 202, 1).unfold(3, 202, 1)
            crop = views[torch.arange(len(x), device=x.device), :, top, left]
        else:
            crop = x[:, :, 11:213, 11:213]
        return (crop - self.mean) / self.std

    def _features(self, images: Tensor) -> Tensor:
        return spatial_softmax(self.keypoints(self.trunk(self._preprocess(images))))

    def forward(self, images: Tensor) -> Tensor:
        x = images.reshape(-1, *images.shape[-3:])
        if self.training and torch.is_grad_enabled() and len(x) > 64:
            # Recompute only the GroupNorm trunk, preserving crop RNG. The projector
            # uses a single BatchNorm pass over the entire batch, including goals.
            features = torch.cat([checkpoint(self._features, chunk, use_reentrant=False)
                                  for chunk in x.split(64)])
        else:
            features = self._features(x)
        return self.projector(features).reshape(*images.shape[:-3], 192)
