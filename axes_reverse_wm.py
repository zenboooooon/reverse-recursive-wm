"""C4-conditioned reverse diffusion. Each command contains four native tics."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from e1_reverse_step_diffusion import DELTA, HIDDEN, SCALE, STEPS
from reverse_transformer import ReverseTransformerWM


def compact(z):
    # T, newest of the four action slots, D
    return torch.cat((z[..., :128], z[..., -(256 + (z.size(-1) - 384) // 4) :]), -1)


class Bridge(nn.Module):
    compact = staticmethod(compact)

    def __init__(self, slot=32):
        super().__init__()
        width = 384 + slot
        self.reverse = ReverseTransformerWM(width, range(90, 0, -10))
        self.endpoint = nn.Linear(384 + 4 * slot, width, bias=False)
        self.time = nn.Embedding(STEPS + 1, width)
        self.denoiser = nn.Sequential(nn.Linear(2 * width, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, width))

    def velocity(self, base, x, t):
        return self.denoiser(torch.cat((base, x + self.time(t)), -1)).float()

    def denoise(self, base, x):
        for j in range(STEPS, 0, -1):
            v = self.velocity(base, x, self.time.weight.new_tensor(j, dtype=torch.long))
            x = math.cos(DELTA) * x - math.sin(DELTA) * v
        return base + SCALE * x

    @staticmethod
    def check(start, goal, temperature):
        if temperature < 0 or not math.isfinite(temperature):
            raise ValueError("Expected finite nonnegative temperature")
        if start.shape != goal.shape or start.ndim != 2 or start.size(-1) not in (512, 768):
            raise ValueError("Both endpoints must be [batch,512 or 768] with full history")

    def forward(self, start, goal, temperature=1.0, rng=None):
        self.check(start, goal, temperature)
        # Keep the interpolation in physical C4 coordinates. Inject all endpoint
        # features into the attention tokens only, including the three older slots.
        history = [self.compact(goal)]
        bases = []
        s = self.compact(start)
        context = [s + self.endpoint(start), history[0] + self.endpoint(goal)]
        for i, fraction in enumerate(self.reverse.fractions):
            tokens = torch.stack(context + history[1:], 1) + self.reverse.position[: i + 2]
            prediction = self.reverse.correction_from_tokens(tokens).float()
            base = (
                prediction
                if self.reverse.direct_prediction
                else torch.lerp(s, history[-1], fraction) + prediction
            )
            bases.append(base)
            x = torch.randn(base.shape, device=s.device, generator=rng) * math.sqrt(temperature)
            history.append(self.denoise(base, x))
        return torch.stack([s, *reversed(history)], 1), torch.stack(bases[::-1], 1)

    def diffusion_loss(self, base, target, rng, paired=False):
        residual = (target - base).detach() / SCALE
        shape = residual[: len(residual) // 2].shape if paired else residual.shape
        t = torch.randint(1, STEPS + 1, shape[:-1], device=base.device, generator=rng)
        noise = torch.randn(shape, device=base.device, generator=rng)
        if paired:
            t = t.repeat(2, 1)
            noise = noise.repeat(2, 1, 1)
        angle = t.unsqueeze(-1) * DELTA
        c, s = angle.cos(), angle.sin()
        v = self.velocity(base, c * residual + s * noise, t)
        return SCALE**2 * F.mse_loss(v, c * noise - s * residual)


def fixed_forward(module, x):
    # Preserve the Jacobian wrt x without accumulating parameter gradients.
    params = {k: v.detach() for k, v in module.named_parameters()}
    return torch.func.functional_call(module, params, (x,))
