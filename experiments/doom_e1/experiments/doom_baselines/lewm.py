"""Doom adaptations of LeWM (2603.19312) and ActSWM (2607.26712).

The paper profiles use separate ViT image geometries, a gated predictor
and a mixed-action CEM planner. The original small CNN remains available
under the common profile. Architectures and objectives checked against:
https://github.com/lucas-maes/le-wm/blob/main/module.py
https://github.com/KeithBlackmore/ActSWM-/blob/main/model/module.py
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .common import Batch, Config, Encoder, Inputs, Plan, quantize, sigreg
from .vit import TinyViT, projector


def _stepwise_sigreg(observed: Tensor, paper: bool) -> Tensor:
    """Regularize across batch members at each time as in LeWM App. D."""
    if paper:
        return sigreg(observed, projections=1024, two_sided=True, by_time=True)
    return torch.stack([sigreg(frame) for frame in observed.unbind(1)]).mean()


class _Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.dim
        self.heads = cfg.heads
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.modulation = nn.Linear(d, 4 * d)
        # As in LeWM, conditioning is initially neutral.
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: Tensor, condition: Tensor) -> Tensor:
        shift, scale, ff_shift, ff_scale = self.modulation(condition).chunk(4, -1)
        qkv = self.qkv(self.norm(x) * (1 + scale) + shift)
        q, k, v = qkv.unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(attention.transpose(1, 2).flatten(2))
        return x + self.mlp(self.norm(x) * (1 + ff_scale) + ff_shift)


class _GatedBlock(nn.Module):
    """The predictor has 16 heads of width 64, despite having a 192-wide residual."""

    def __init__(self, cfg: Config):
        super().__init__()
        d, inner = cfg.dim, 64 * cfg.heads
        self.heads = cfg.heads
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        nn.init.zeros_(self.modulation[1].weight)
        nn.init.zeros_(self.modulation[1].bias)
        self.norm = nn.LayerNorm(d, eps=1e-6, elementwise_affine=False)
        # Each sublayer normalizes again after modulation, as in both releases.
        self.qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * inner, bias=False))
        self.output = nn.Sequential(nn.Linear(inner, d), nn.Dropout(0.1))
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2048), nn.GELU(),
                                 nn.Dropout(0.1), nn.Linear(2048, d), nn.Dropout(0.1))

    def forward(self, x: Tensor, controls: Tensor) -> Tensor:
        a, b, gate1, c, d, gate2 = self.modulation(controls).chunk(6, dim=-1)
        mixed = self.qkv(self.norm(x) * (1 + b) + a)
        q, k, v = mixed.unflatten(-1, (3, self.heads, 64)).permute(2, 0, 3, 1, 4)
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                                    dropout_p=0.1 if self.training else 0.)
        x = x + gate1 * self.output(attention.transpose(1, 2).flatten(2))
        return x + gate2 * self.mlp(self.norm(x) * (1 + d) + c)


class _PaperPredictor(nn.Module):
    """Outgoing-action conditioned causal predictor, one output per context position."""

    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.dim
        self.position = nn.Parameter(torch.randn(1, cfg.history, d))
        self.action_patch = nn.Conv1d(36, 10, 1)
        self.embed = nn.Sequential(nn.Linear(10, 4 * d), nn.SiLU(), nn.Linear(4 * d, d))
        self.blocks = nn.ModuleList(_GatedBlock(cfg) for _ in range(6))
        self.norm = nn.LayerNorm(d)
        self.project = projector(d)

    def forward(self, states: Tensor, outgoing: Tensor) -> Tensor:
        x = states + self.position
        controls = self.embed(self.action_patch(outgoing.transpose(1, 2)).transpose(1, 2))
        for block in self.blocks:
            x = block(x, controls)
        return self.project(self.norm(x).flatten(0, 1)).reshape_as(x)


class LeWM(nn.Module):
    """One-step teacher forcing with gradients through both encoder branches."""

    image_geometry = (224, 14)

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.paper = cfg.profile == "paper"
        if self.paper:
            if (cfg.channels, cfg.dim, cfg.heads) != (3, 192, 16):
                raise ValueError("Expected RGB, latent width 192 and 16 predictor heads")
            self.encoder = TinyViT(*self.image_geometry)
            self.predictor = _PaperPredictor(cfg)
            return
        self.encoder = Encoder(cfg)
        d = cfg.dim
        self.pos = nn.Parameter(torch.randn(1, cfg.history, d) * 0.02)
        # Each observation has an incoming command and a proposed outgoing one.
        self.controls = nn.Sequential(nn.Linear(72, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(_Block(cfg) for _ in range(6))
        self.project = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    def _step(self, z: Tensor, commands: Tensor) -> Tensor:
        """Predict t+1 from N visual tokens and N+1 actions ending at t+1."""
        if self.paper:
            # The bank indexes arrival commands. Each departure is the next
            # image's arrival, including the proposed action at this step.
            return self.predictor(z, commands[:, 1:])[:, -1]
        x = z + self.pos
        condition = self.controls(torch.cat((commands[:, :-1], commands[:, 1:]), -1))
        for block in self.blocks:
            x = block(x, condition)
        return self.project(x[:, -1])

    def loss(self, batch: Batch) -> dict[str, Tensor]:
        n = self.cfg.history
        observed = self.encoder(torch.cat((batch.inputs.frames, batch.future), 1))
        commands = torch.cat((batch.inputs.past, batch.actions), 1)
        # Shift each sliding context by one for the next-frame supervision.
        # The predictor's causal attention prevents looking ahead in a window.
        contexts = observed[:, :-1].unfold(1, n, 1).transpose(-1, -2)
        controls = commands.unfold(1, n + 1, 1).transpose(-1, -2)
        if self.paper:
            # Supervise every one-step prediction in each sliding context,
            # matching the full sequence target in LeWM's train.py.
            predicted = self.predictor(contexts.flatten(0, 1), controls[:, :, 1:].flatten(0, 1))
            targets = observed[:, 1:].unfold(1, n, 1).transpose(-1, -2).flatten(0, 1)
            prediction = F.mse_loss(predicted, targets)
        else:
            predicted = self._step(contexts.flatten(0, 1), controls.flatten(0, 1))
            prediction = F.mse_loss(predicted, observed[:, n:].flatten(0, 1))
        reg = _stepwise_sigreg(observed, self.paper)
        return {"loss": prediction + 0.1 * reg, "prediction": prediction, "sigreg": reg}

    def _rollout(self, history: Tensor, past: Tensor, actions: Tensor) -> Tensor:
        """Autoregressive predictions for K alternative futures of each start."""
        b, k, h, _ = actions.shape
        n = self.cfg.history
        context = history.repeat_interleave(k, dim=0)
        commands = torch.cat((past.repeat_interleave(k, dim=0), actions.flatten(0, 1)), 1)
        predictions = []
        for t in range(h):
            z = self._step(context, commands[:, t:t + n + 1])
            predictions.append(z)
            context = torch.cat((context[:, 1:], z[:, None]), 1)
        return torch.stack(predictions, 1).unflatten(0, (b, k))

    def rollout(self, inputs: Inputs, actions: Tensor) -> Tensor:
        """Return [batch, candidates, horizon, dim] without consulting the goal."""
        return self._rollout(self.encoder(inputs.frames), inputs.past, actions)

    def _score(self, history: Tensor, past: Tensor, goal: Tensor, actions: Tensor) -> Tensor:
        predicted = self._rollout(history, past, actions)
        return (predicted[:, :, -1] - goal[:, None]).square().mean(-1)

    def score(self, inputs: Inputs, actions: Tensor) -> Tensor:
        return self._score(self.encoder(inputs.frames), inputs.past, self.encoder(inputs.goal), actions)

    @staticmethod
    def round_sizes(candidates: int) -> list[int]:
        if candidates < 1:
            raise ValueError("candidates must be positive")
        rounds = max(1, min(8, candidates // 8))
        size, extra = divmod(candidates, rounds)
        return [size + int(i < extra) for i in range(rounds)]

    @torch.no_grad()
    def plan(self, inputs: Inputs, candidates: int, generator: torch.Generator) -> Plan:
        """CEM with a total budget including every round, selecting the best legal sample."""
        sizes = self.round_sizes(candidates)
        history = self.encoder(inputs.frames)
        goal = self.encoder(inputs.goal)
        b, h = len(history), self.cfg.horizon
        device = history.device
        mean = torch.zeros(b, 1, h, 4, 3, device=device)
        # No test action statistics. Use a fixed prior in native Doom units.
        initial_std = mean.new_tensor([50 / 127, 40 / 127, 2048 / 32768])
        std = initial_std
        prior = mean.new_tensor([0.2, 0.05, 0.01, 0.5, 0.5, 0.5])
        probability = prior
        plans, costs = [], []
        for index, count in enumerate(sizes):
            # Correlate adjacent tics within a decision while keeping all four
            # individually controllable. Axis noise has unit marginal variance.
            shape = (b, count, h)
            noise = torch.randn(*shape, 5, 3, device=device, generator=generator)
            axes = mean + std * (math.sqrt(0.75) * noise[..., :1, :] + 0.5 * noise[..., 1:, :])
            draws = torch.rand(*shape, 5, 6, device=device, generator=generator)
            share = torch.rand(*shape, 4, 1, device=device, generator=generator) < 0.75
            flags = torch.where(share, draws[..., :1, :], draws[..., 1:, :]) < probability
            commands = quantize(torch.cat((axes, flags.float()), -1).flatten(-2))
            cost = self._score(history, inputs.past, goal, commands)
            plans.append(commands)
            costs.append(cost)
            if index + 1 == len(sizes):
                break
            elite_count = max(2, math.ceil(count / 8))
            ids = cost.topk(elite_count, largest=False).indices
            elite = commands.gather(1, ids[:, :, None, None].expand(-1, -1, h, 36))
            elite = elite.unflatten(-1, (4, 9))
            std, mean = torch.std_mean(elite[..., :3], dim=1, correction=0, keepdim=True)
            std = std.maximum(0.1 * initial_std)
            # Weapon-select bits are meaningful only with BT_CHANGE asserted.
            # One prior pseudo-observation keeps rare buttons reachable.
            bits = elite[..., 3:]
            totals = bits.sum(1, keepdim=True)
            common = (totals[..., :3] + prior[:3]) / (elite_count + 1)
            weapon = (totals[..., 3:] + prior[3:]) / (totals[..., 2:3] + 1)
            probability = torch.cat((common, weapon), -1)
        return Plan(torch.cat(plans, 1), torch.cat(costs, 1))


class ActSWM(LeWM):
    """Rollout supervision, finite-margin separation and a shared frozen IDM."""

    image_geometry = (128, 16)

    def __init__(self, cfg: Config):
        super().__init__(cfg)
        if self.paper:
            self.idm = nn.Sequential(nn.Linear(cfg.dim * 2, 512), nn.SiLU(),
                                     nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 36))
        else:
            self.idm = nn.Sequential(nn.Linear(cfg.dim * 2, 512), nn.GELU(), nn.Linear(512, 36))
        self.idm.requires_grad_(False)

    def _readout_loss(self, initial: Tensor, future: Tensor, target: Tensor) -> Tensor:
        previous = torch.cat((initial[:, None], future[:, :-1]), 1)
        # The readout is fixed. Gradients still flow into both adjacent states.
        return F.mse_loss(self.idm(torch.cat((previous, future), -1)), target)

    def loss(self, batch: Batch) -> dict[str, Tensor]:
        n = self.cfg.history
        observed = self.encoder(torch.cat((batch.inputs.frames, batch.future), 1))
        target = observed[:, n:]
        if self.paper:
            # Follow the paper's zero-input probe from the first departure.
            # Use paired dropout masks so the hinge cannot reward random noise.
            # The public code shares the first command and draws independent masks.
            devices = [observed.device] if observed.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                recorded = self._rollout(observed[:, :n], batch.inputs.past, batch.actions[:, None])[:, 0]
            zeros = torch.zeros_like(batch.actions[:, None])
            probe = self._rollout(observed[:, :n], batch.inputs.past, zeros)[:, 0]
        else:
            actions = torch.stack((batch.actions, torch.zeros_like(batch.actions)), 1)
            recorded, probe = self._rollout(observed[:, :n], batch.inputs.past, actions).unbind(1)
        prediction = F.mse_loss(recorded, target)
        distance = 1 - F.cosine_similarity(recorded, probe, dim=-1)
        hinge = F.relu(0.3 - distance).mean()
        real_idm = self._readout_loss(observed[:, n - 1], target, batch.actions)
        pred_idm = self._readout_loss(observed[:, n - 1], recorded, batch.actions)
        reg = _stepwise_sigreg(observed, self.paper)
        loss = prediction + 0.5 * hinge + real_idm + pred_idm + 0.09 * reg
        return {"loss": loss, "prediction": prediction, "hinge": hinge,
                "idm_observed": real_idm, "idm_predicted": pred_idm, "sigreg": reg}
