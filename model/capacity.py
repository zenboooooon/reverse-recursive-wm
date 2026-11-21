"""Recursive latent prediction, EMA targets, and representation losses."""
from __future__ import annotations

import copy
from dataclasses import asdict
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .encoder import ContextEncoder, ModelConfig, SpatialViT

SCHEDULE = (89, 78, 67, 56, 45, 34, 23, 12, 1)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def new_encoder(width=256, spatial_layers=4, temporal_layers=2, image_size=96):
    if width < 4 or width % 4 or min(spatial_layers, temporal_layers) < 1:
        raise ValueError("Width must be divisible by four; layers must be positive")
    config = ModelConfig(image_size=image_size, width=width, spatial_layers=spatial_layers,
                         temporal_layers=temporal_layers, history_actions=0)
    return ContextEncoder(config, SpatialViT)


class ReverseWM(nn.Module):
    def __init__(self, width, hidden=128):
        super().__init__()
        self.width, self.hidden = width, hidden
        self.schedule = SCHEDULE
        self.fractions = tuple(p / previous for p, previous in zip(SCHEDULE, (100, *SCHEDULE[:-1])))
        self.midpoint = nn.Sequential(nn.Linear(width * 3, hidden), nn.GELU(),
                                      nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, width))

    def predict_stage(self, current, endpoint, stage_index):
        features = torch.cat((current, endpoint, endpoint - current), dim=-1)
        return torch.lerp(current, endpoint, self.fractions[stage_index]) + self.midpoint(features)

    def unroll(self, current, goal):
        endpoint, stages = goal, []
        for stage in range(len(self.schedule)):
            endpoint = self.predict_stage(current, endpoint, stage)
            stages.append(endpoint)
        return torch.stack(stages, dim=1)

    def plan(self, current, goal, max_depth=None, cosine_threshold=None):
        if max_depth not in (None, len(self.schedule)) or cosine_threshold is not None:
            raise ValueError("This experiment uses all configured recursive stages")
        stages = self.unroll(current, goal)
        return (stages[:, -1], torch.full((len(current),), len(self.schedule), device=current.device,
                                        dtype=torch.long),
                torch.zeros(len(current), device=current.device, dtype=torch.bool))


def context_regularization(features, std_target=1.):
    with torch.autocast(features.device.type, enabled=False):
        x = features.float()
        if x.ndim != 2 or len(x) < 2 or x.shape[1] < 2:
            raise ValueError("Expected at least two multidimensional latent states")
        d = x.shape[1]
        centered = x - x.mean(0)
        covariance = centered.T @ centered / (len(x) - 1)
        variance_loss = F.relu(std_target - torch.sqrt(covariance.diagonal() + 1e-4)).mean()
        off = covariance - torch.diag_embed(covariance.diagonal())
        # Mean over ordered dimension pairs, calibrated to the existing d=256 loss.
        covariance_loss = off.square().sum() * (255. / (d * (d - 1)))
    return variance_loss, covariance_loss


class CapacityModel(nn.Module):
    def __init__(self, width=256, spatial_layers=4, temporal_layers=2, seed=0,
                 ema_momentum=.996, wm_hidden=128, image_size=96):
        super().__init__()
        self.width, self.ema_momentum = width, ema_momentum
        self.encoder_frozen = False
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.encoder = new_encoder(width, spatial_layers, temporal_layers, image_size)
            # WM initialization independent of how many RNG draws the encoder consumes.
            torch.manual_seed(seed + 17019)
            self.wm = ReverseWM(width, wm_hidden)
        self.target_encoder = copy.deepcopy(self.encoder).eval().requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.target_encoder.eval()
        if self.encoder_frozen:
            self.encoder.eval()
        return self

    def freeze_encoder(self):
        self.encoder_frozen = True
        self.encoder.eval().requires_grad_(False)
        self.target_encoder.load_state_dict(self.encoder.state_dict(), strict=True)
        self.target_encoder.eval().requires_grad_(False)

    @torch.no_grad()
    def update_target(self):
        if self.encoder_frozen:
            return
        source = dict(self.encoder.named_parameters())
        for name, value in self.target_encoder.named_parameters():
            value.mul_(self.ema_momentum).add_(source[name], alpha=1 - self.ema_momentum)
        for name, value in self.target_encoder.named_buffers():
            value.copy_(dict(self.encoder.named_buffers())[name])

    @staticmethod
    def _spatial(encoder, frames, microbatch, device):
        return torch.cat([encoder.spatial(part.to(device=device, dtype=torch.float32))
                          for part in frames.split(microbatch)])

    @staticmethod
    def _contexts(encoder, spatial, windows, valid, microbatch):
        windows, valid = windows.to(spatial.device), valid.to(spatial.device)
        return torch.cat([encoder.from_spatial(spatial[w], m)
                          for w, m in zip(windows.split(microbatch), valid.split(microbatch))])

    def losses(self, batch, online_microbatch=32, target_microbatch=128):
        device = next(self.parameters()).device
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            spatial = self._spatial(self.encoder, batch[0], online_microbatch, device)
            online = self._contexts(self.encoder, spatial, batch[1], batch[2], online_microbatch)
            v = len(online) // 2
            current, goal = online[:v], online[v:]
            with torch.no_grad():
                spatial_target = self._spatial(self.target_encoder, batch[3], target_microbatch, device)
                targets = self._contexts(self.target_encoder, spatial_target, batch[4], batch[5],
                                         target_microbatch).reshape(v, -1, self.width)
            predictions = self.wm.unroll(current, goal)
            if predictions.shape != targets.shape:
                raise ValueError("Expected one latent target per prediction stage")
            per_stage = F.smooth_l1_loss(predictions.float(), targets.float(), reduction="none").mean((0, 2))
            stage_loss = per_stage.mean()
            variance, covariance = context_regularization(online)
            total = stage_loss if self.encoder_frozen else stage_loss + variance + .01 * covariance
        return {"total": total, "video_stage": stage_loss, "video_terminal": per_stage[-1],
                "variance": variance, "covariance": covariance, "per_stage": per_stage,
                "online_unique_frames": len(batch[0]), "teacher_unique_frames": len(batch[3])}

    def architecture(self):
        return {**asdict(self.encoder.config), "wm_hidden": self.wm.hidden,
                "encoder_parameters": sum(p.numel() for p in self.encoder.parameters()),
                "wm_parameters": sum(p.numel() for p in self.wm.parameters())}
