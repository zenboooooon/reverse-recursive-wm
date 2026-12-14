"""Conditional diffusion over residuals of the ViZDoom WM's pooled latent vectors."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class LatentDiffusionWM(nn.Module):
    """Generate one intermediate latent per recursive stage with a shared denoiser."""

    def __init__(self, width, hidden, schedule, sampling_steps, *, joint=False):
        super().__init__()
        self.width, self.hidden = width, hidden
        self.schedule = tuple(schedule)
        if not self.schedule or sampling_steps < 1:
            raise ValueError("At least one WM stage and one diffusion step are required")
        self.joint = joint
        self.sampling_steps = sampling_steps
        self.fractions = tuple(p / q for p, q in zip(self.schedule, (100, *self.schedule[:-1])))
        self.register_buffer("_fractions", torch.tensor(self.fractions, dtype=torch.float32), persistent=False)

        self.condition_projection = nn.Linear(3 * width, hidden)
        self.stage_embedding = None if joint else nn.Parameter(torch.zeros(len(self.schedule), hidden))
        output_width = width * len(self.schedule) if joint else width
        self.register_buffer("_goal_fractions", torch.tensor(self.schedule).float() / 100, persistent=False)
        self.noisy_projection = nn.Linear(output_width, hidden, bias=False)
        self.level_projection = nn.Linear(2, hidden, bias=False)
        self.velocity_head = nn.Sequential(
            nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, output_width)
        )

        # x(theta) = cos(theta) * clean + sin(theta) * noise. Start at pure noise.
        step_angle = (math.pi / 2) / sampling_steps
        levels = [(0.0, 1.0)] + [
            (math.cos(i * step_angle), math.sin(i * step_angle))
            for i in range(sampling_steps - 1, 0, -1)
        ]
        self.register_buffer("_sampling_levels", torch.tensor(levels, dtype=torch.float32), persistent=False)
        self._step_cos = 0.0 if sampling_steps == 1 else math.cos(step_angle)
        self._step_sin = math.sin(step_angle)

    def _condition(self, current, endpoint, stage_embedding):
        features = torch.cat((current, endpoint, endpoint - current), dim=-1)
        return self.condition_projection(features.to(self.condition_projection.weight.dtype)) + stage_embedding

    def _velocity(self, noisy, condition, level_features):
        projected = self.noisy_projection(noisy.to(self.noisy_projection.weight.dtype))
        return self.velocity_head(projected + condition + level_features).float()

    def denoising_loss(self, current, goal, targets, *, generator=None):
        """Train on full trajectories in joint mode or teacher-forced endpoints in recursive mode."""
        batch = len(current)
        if targets.shape != (batch, len(self.schedule), self.width):
            raise ValueError("Expected targets shaped [batch, WM stages, latent width]")
        targets = targets.detach().float()
        if self.joint:
            base = self._joint_base(current, goal)
            clean = (targets - base.detach()).flatten(1)
            condition = self._condition(current, goal, 0)
        else:
            endpoints = torch.cat((goal.float().unsqueeze(1), targets[:, :-1]), dim=1)
            origins = current.float().unsqueeze(1).expand_as(endpoints)
            base = torch.lerp(origins, endpoints, self._fractions.float().view(1, -1, 1))
            clean = targets - base.detach()
            condition = self._condition(origins, endpoints, self.stage_embedding)

        angle = torch.rand((*clean.shape[:-1], 1), device=current.device, dtype=torch.float32,
                           generator=generator) * (math.pi / 2)
        alpha, sigma = angle.cos(), angle.sin()
        noise = torch.randn(clean.shape, device=clean.device, dtype=torch.float32, generator=generator)
        noisy = alpha * clean + sigma * noise
        target_velocity = alpha * noise - sigma * clean

        levels = torch.cat((alpha, sigma), dim=-1).to(self.level_projection.weight.dtype)
        velocity = self._velocity(noisy, condition, self.level_projection(levels))
        return F.mse_loss(velocity, target_velocity)

    def _joint_base(self, current, goal):
        return torch.lerp(current.float()[:, None], goal.float()[:, None], self._goal_fractions.view(1, -1, 1))

    def _sample_residual(self, base, condition, level_features, generator, initial_noise=None,
                         repel_clean=None):
        residual = (torch.randn(base.shape, device=base.device, dtype=torch.float32, generator=generator)
                    if initial_noise is None else initial_noise.reshape_as(base).float())
        for step, features in enumerate(level_features.unbind()):
            velocity = self._velocity(residual, condition, features)
            # Deterministic DDIM update for v-prediction, rotating back by one
            # equal angle. The final update reaches theta=0 (the clean residual).
            updated = self._step_cos * residual - self._step_sin * velocity
            if repel_clean is not None:
                # v-prediction gives x0 = alpha * x_t - sigma * v at the current noise level.
                alpha, sigma = self._sampling_levels[step]
                states = (base + alpha * residual - sigma * velocity).reshape(len(base), -1, self.width)
                updated = updated + (self._step_sin * sigma) * repel_clean(states).flatten(1)
            residual = updated
        return residual

    def unroll(self, current, goal, *, generator=None, initial_noise=None, repel_clean=None):
        """Sample a differentiable trajectory from current and goal alone (B × S × D)."""
        current, endpoint = current.float(), goal.float()
        level_features = self.level_projection(self._sampling_levels.to(self.level_projection.weight.dtype))
        if initial_noise is not None and (not self.joint or initial_noise.shape != (len(current),len(self.schedule),self.width)):
            raise ValueError("Joint initial noise must match [batch, stages, width]")
        if repel_clean is not None and not self.joint:
            raise ValueError("Candidate repulsion requires joint trajectory sampling")
        if self.joint:
            base = self._joint_base(current, endpoint)
            condition = self._condition(current, endpoint, 0)
            residual = self._sample_residual(base.flatten(1), condition, level_features, generator, initial_noise,
                                             repel_clean)
            return base + residual.reshape_as(base)
        stages = []
        for stage, fraction in enumerate(self.fractions):
            base = torch.lerp(current, endpoint, fraction)
            condition = self._condition(current, endpoint, self.stage_embedding[stage])
            residual = self._sample_residual(base, condition, level_features, generator)
            endpoint = base + residual
            stages.append(endpoint)
        return torch.stack(stages, dim=1)

    def plan(self, current, goal, max_depth=None, cosine_threshold=None, *, generator=None):
        """Return the last latent, number of stages, and early-stop flags."""
        if max_depth not in (None, len(self.schedule)) or cosine_threshold is not None:
            raise ValueError("This experiment uses all configured recursive stages")
        final = self.unroll(current, goal, generator=generator)[:, -1]
        depths = torch.full((len(current),), len(self.schedule), device=current.device, dtype=torch.long)
        return final, depths, torch.zeros_like(depths, dtype=torch.bool)
