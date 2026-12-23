"""Doom adaptation of Fu et al., LeWAM (https://arxiv.org/abs/2610.12818).

The dynamics stride is one Doom decision (4 tics). Flow predicts two
decisions, feeding the first back through the dynamics at every rollout step.
The paper profile follows the released model at MinghaoFu/lewam, commit
e527ec18588402ba49efa5408c35c104d5251f39. Four observations with incoming
commands and the open-loop evaluation horizon follow the Doom protocol.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .common import Batch, Config, Encoder, Inputs, Plan, quantize, sigreg
from .spatial_softmax import ResNetKeypoints


TICS = 4
CHUNK = 2 * TICS
COMMAND = 9


def _attention_mask(history: int) -> Tensor:
    """Order is history, state query, clean tics, goal, noisy tics (Eq. 10)."""
    goal = history + 1 + TICS
    mask = torch.eye(goal + 1 + CHUNK, dtype=torch.bool)
    mask[:, :history] = True
    mask[goal, :history] = False
    mask[history, history + 1:goal] = True
    mask[history + 1:goal, history + 1:goal] = torch.ones(TICS, TICS).tril()
    mask[goal + 1:, goal] = True
    mask[goal + 1:, goal + 1:] = torch.ones(CHUNK, CHUNK).tril()
    return mask


class _Expert(nn.Module):
    def __init__(self, dim: int, paper: bool):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=not paper)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=not paper)
        if paper:
            self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(0.1),
                                    nn.Linear(4 * dim, dim))
        else:
            self.out = nn.Sequential(self.out, nn.Dropout(0.1))
            self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim),
                                    nn.Dropout(0.1))


def _modulate_noisy(x: Tensor, scale: Tensor, shift: Tensor | float = 0.0) -> Tensor:
    return torch.cat((x[:, :-CHUNK], x[:, -CHUNK:] * scale + shift), dim=1)


class _MoTBlock(nn.Module):
    """Two experts, one masked attention. Only noisy tics receive AdaLN-Zero."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.heads = cfg.heads
        paper = cfg.profile == "paper"
        self.state = _Expert(cfg.dim, paper)
        self.action = _Expert(cfg.dim, paper)
        self.dropout = 0.1 if paper else 0.
        self.modulation = nn.Linear(cfg.dim if paper else 512, 6 * cfg.dim)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, z: Tensor, a: Tensor, mask: Tensor, condition: Tensor | None):
        normalized = self.action.norm1(a)
        if condition is not None:
            s1, b1, g1, s2, b2, g2 = self.modulation(condition)[:, None].chunk(6, dim=-1)
            normalized = _modulate_noisy(normalized, 1 + s1, b1)
        qkv = torch.cat((self.state.qkv(self.state.norm1(z)), self.action.qkv(normalized)), dim=1)
        q, k, v = qkv.reshape(len(z), qkv.size(1), 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        joined = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                                dropout_p=self.dropout if self.training else 0.)
        dz, da = joined.transpose(1, 2).flatten(2).split([z.size(1), a.size(1)], dim=1)
        z = z + self.state.out(dz)
        z = z + self.state.ff(self.state.norm2(z))
        da = self.action.out(da)
        a = a + (da if condition is None else _modulate_noisy(da, g1))
        normalized = self.action.norm2(a)
        if condition is not None:
            normalized = _modulate_noisy(normalized, 1 + s2, b2)
        da = self.action.ff(normalized)
        return z, a + (da if condition is None else _modulate_noisy(da, g2))


def _bound(actions: Tensor) -> Tensor:
    tics = actions.unflatten(-1, (TICS, COMMAND))
    return torch.cat((tics[..., :3].clamp(-1, 1), tics[..., 3:].clamp(0, 1)), dim=-1).flatten(-2)


class LeWAM(nn.Module):
    def __init__(self, cfg: Config, refine_steps: int = 5, flow_steps: int = 8):
        super().__init__()
        if refine_steps < 0 or flow_steps < 1:
            raise ValueError("Expected nonnegative refinement count and positive Euler step count")
        self.cfg = cfg
        self.refine_steps = refine_steps
        self.flow_steps = flow_steps
        d = cfg.dim
        self.paper = cfg.profile == "paper"
        if self.paper:
            if (d, cfg.heads, cfg.channels) != (192, 4, 3):
                raise ValueError("LeWAM paper profile requires RGB, width 192, four heads")
            self.encoder = ResNetKeypoints()
            # The extra incoming-command residual starts neutral.
            self.incoming = nn.Linear(TICS * COMMAND, d, bias=False)
            nn.init.zeros_(self.incoming.weight)
            self.history_proj = nn.Linear(d, d)
            self.goal_proj = nn.Linear(d, d)
            self.action_proj = nn.Linear(COMMAND, d)
            self.state_types = nn.Embedding(3, d)
            self.action_types = nn.Embedding(2, d)
            self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.history_pos = nn.Parameter(torch.zeros(1, cfg.history, d))
            self.state_pos = nn.Parameter(torch.zeros(1, 1, d))
            self.action_pos = nn.Parameter(torch.zeros(1, CHUNK, d))
            self.flow_time = nn.Linear(d, d)
            self.remaining_time = nn.Linear(d, d)
            self.register_buffer("frequencies", torch.exp(-math.log(10000) * torch.arange(d // 2) / (d // 2)))
            self.register_buffer("action_mean", torch.zeros(TICS * COMMAND))
            self.register_buffer("action_std", torch.ones(TICS * COMMAND))
        else:
            self.encoder = Encoder(cfg)
            self.incoming = nn.Linear(TICS * COMMAND, d)
            self.clean = nn.Linear(COMMAND, d)
            self.noisy = nn.Linear(COMMAND, d)
            self.times = nn.Sequential(nn.Linear(256, 512), nn.SiLU())
            self.register_buffer("frequencies", torch.exp(-math.log(10000) * torch.arange(64) / 64))
        self.blocks = nn.ModuleList(_MoTBlock(cfg) for _ in range(4))
        self.state_readout = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.velocity = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, COMMAND))
        h = cfg.history
        mask = _attention_mask(h)
        if self.paper:
            # The released MoT processes the goal with the state expert. It may
            # read history, but only noisy actions may attend to it.
            g = h + 1 + TICS
            mask[g, :h] = True
            self.register_buffer("dynamics_mask", mask[:g, :g].clone())
            order = [*range(h + 1), g, *range(h + 1, g), *range(g + 1, len(mask))]
            mask = mask[order][:, order]
            policy = [*range(h), h + 1, *range(g + 1, len(mask))]
        else:
            self.position = nn.Parameter(torch.randn(1, len(mask), d) * 0.02)
            policy = torch.ones(len(mask), dtype=torch.bool)
            policy[h:h + 1 + TICS] = False
        self.register_buffer("mask", mask)
        self.register_buffer("policy_mask", mask[policy][:, policy])

    @torch.no_grad()
    def fit_action_stats(self, uv) -> None:
        """Fit per-tic z-scores exclusively from valid training commands."""
        if not self.paper:
            return
        total = torch.zeros(COMMAND, dtype=torch.float64)
        squares = torch.zeros_like(total)
        count = 0
        for row in uv.train:
            native, valid = uv._commands(row["id"])
            a = torch.from_numpy(native[valid.astype(bool)])
            motion = a[:, :3].double() / torch.tensor([127., 127., 32768.])
            buttons = (a[:, 3:4] >> torch.arange(6)) & 1
            values = torch.cat((motion, buttons), -1)
            total += values.sum(0)
            squares += values.square().sum(0)
            count += len(a)
        if not count:
            raise ValueError("No valid training ticcmds")
        mean = total / count
        std = (squares / count - mean.square()).clamp_min(0).sqrt()
        std[std < 1e-7] = 1
        self.action_mean.copy_(mean.repeat(TICS))
        self.action_std.copy_(std.repeat(TICS))

    def _normalize(self, actions: Tensor) -> Tensor:
        return (actions - self.action_mean) / self.action_std if self.paper else actions

    def _legal(self, values: Tensor) -> Tensor:
        return quantize(values * self.action_std + self.action_mean if self.paper else values)

    def _paper_tokens(self, history, clean, goal, noisy, times):
        types, actions = self.state_types.weight, self.action_types.weight
        states = [self.history_proj(history) + self.history_pos + types[0]]
        commands = []
        condition = None
        if clean is not None:
            query = self.query + self.state_pos + types[1]
            states.append(query.expand(len(history), -1, -1))
            commands.append(self.action_proj(clean) + self.action_pos[:, :TICS] + actions[0])
        if noisy is not None:
            states.append(self.goal_proj(goal[:, None]) + types[2])
            commands.append(self.action_proj(noisy) + self.action_pos + actions[1])
            phase = times[..., None] * self.frequencies
            flow, remaining = torch.cat((phase.sin(), phase.cos()), -1).unbind(1)
            condition = F.silu(self.flow_time(flow) + self.remaining_time(remaining))
        mask = self.mask
        if clean is None:
            mask = self.policy_mask
        elif noisy is None:
            mask = self.dynamics_mask
        return torch.cat(states, 1), torch.cat(commands, 1), mask, condition

    def _common_tokens(self, history, clean, goal, noisy, times):
        h = self.cfg.history
        z = history + self.position[:, :h]
        action_tokens = []
        mask = self.mask
        condition = None
        if clean is not None:
            z = torch.cat((z, self.position[:, h:h+1].expand(len(z), -1, -1)), dim=1)
            action_tokens.append(self.clean(clean) + self.position[:, h+1:h+1+TICS])
        else:
            mask = self.policy_mask
        if noisy is not None:
            action_tokens.extend((goal[:, None] + self.position[:, -CHUNK-1:-CHUNK],
                                  self.noisy(noisy) + self.position[:, -CHUNK:]))
            # Two 128-D sinusoids encode flow time and normalized remaining horizon.
            phase = times[..., None] * self.frequencies * 1000
            condition = self.times(torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(1))
        else:
            mask = mask[:h+1+TICS, :h+1+TICS]
        return z, torch.cat(action_tokens, 1), mask, condition

    def _predict(
        self, history: Tensor, clean: Tensor | None = None, *,
        goal: Tensor | None = None, noisy: Tensor | None = None, times: Tensor | None = None,
    ) -> tuple[Tensor | None, Tensor | None]:
        embed = self._paper_tokens if self.paper else self._common_tokens
        z, a, mask, condition = embed(history, clean, goal, noisy, times)
        for block in self.blocks:
            z, a = block(z, a, mask, condition)
        state = self.state_readout(z[:, self.cfg.history]) if clean is not None else None
        velocity = self.velocity(a[:, -CHUNK:]) if noisy is not None else None
        return state, velocity

    def loss(self, batch: Batch) -> dict[str, Tensor]:
        b, horizon, _ = batch.actions.shape
        frames = torch.cat((batch.inputs.frames, batch.future), dim=1)
        if self.paper:
            # BatchNorm sees all views together. The goal gets its own crop.
            encoded = self.encoder(torch.cat((frames, batch.inputs.goal[:, None]), dim=1))
            z, goal = encoded[:, :-1], encoded[:, -1]
        else:
            z, goal = self.encoder(frames), self.encoder(batch.inputs.goal)
        actions = self._normalize(batch.actions)
        incoming = torch.cat((self._normalize(batch.inputs.past), actions), dim=1)
        past = z[:, :-1] + self.incoming(incoming[:, :-1])
        history = past.unfold(1, self.cfg.history, 1).transpose(-1, -2).flatten(0, 1)
        # Every decision teaches a one-step transition and a two-decision flow.
        # The final decision has no second chunk half. Exclude those slots.
        tics = actions.unflatten(-1, (TICS, COMMAND))
        second = F.pad(tics[:, 1:], (0, 0, 0, 0, 0, 1))
        chunk = torch.cat((tics, second), dim=2).flatten(0, 1)
        noise = torch.randn_like(chunk)
        s = torch.rand(b * horizon, device=chunk.device)
        remaining = torch.arange(horizon, 0, -1, device=chunk.device).repeat(b) / self.cfg.horizon
        pred, velocity = self._predict(
            history, chunk[:, :TICS], goal=goal.repeat_interleave(horizon, dim=0),
            noisy=torch.lerp(noise, chunk, s[:, None, None]), times=torch.stack((s, remaining), 1),
        )
        dynamics = F.mse_loss(pred, z[:, self.cfg.history:].flatten(0, 1))
        error = (velocity - (chunk - noise)).square().reshape(b, horizon * CHUNK, COMMAND)
        if self.paper:
            # The reference averages over valid flow slots per decision before
            # averaging decisions. The final half chunk contains padding.
            per_half = error.reshape(b, horizon, 2, TICS * COMMAND).mean(-1)
            weights = torch.ones_like(per_half)
            weights[:, -1, 1] = 0
            flow = ((per_half * weights).sum(-1) / weights.sum(-1)).mean()
            # One projected Gaussianity test per history position, target and goal.
            # z[:, i:i+horizon] pools the same slot over the H valid starts.
            groups = [z[:, i:i+horizon] for i in range(self.cfg.history + 1)] + [goal]
            reg = torch.stack([sigreg(group, projections=1024, two_sided=True)
                               for group in groups]).mean()
        else:
            flow = error[:, :-TICS].mean()
            reg = sigreg(z)
        return {"loss": dynamics + flow + 0.04 * reg, "dynamics": dynamics, "flow": flow, "sigreg": reg}

    def _history(self, inputs: Inputs, candidates: int) -> Tensor:
        history = self.encoder(inputs.frames) + self.incoming(self._normalize(inputs.past))
        return history.repeat_interleave(candidates, dim=0)

    def _advance(self, history: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        pred, _ = self._predict(history, action.unflatten(-1, (TICS, COMMAND)))
        token = pred + self.incoming(action)
        return pred, torch.cat((history[:, 1:], token[:, None]), dim=1)

    def _rollout(self, history: Tensor, actions: Tensor) -> Tensor:
        states = []
        for action in actions.flatten(0, 1).unbind(1):
            pred, history = self._advance(history, action)
            states.append(pred)
        return torch.stack(states, dim=1).unflatten(0, actions.shape[:2])

    def rollout(self, inputs: Inputs, actions: Tensor) -> Tensor:
        return self._rollout(self._history(inputs, actions.size(1)), self._normalize(actions))

    def _cost(self, history: Tensor, goal: Tensor, actions: Tensor) -> Tensor:
        return (self._rollout(history, actions)[:, :, -1] - goal[:, None]).square().mean(-1)

    def score(self, inputs: Inputs, actions: Tensor) -> Tensor:
        return self._cost(self._history(inputs, actions.size(1)), self.encoder(inputs.goal), self._normalize(actions))

    # Bound activation memory during flow sampling and action refinement.
    candidate_chunk_size = 128

    def _sample(self, history: Tensor, goal: Tensor, noise: Tensor) -> Tensor:
        population = len(history) // len(goal)
        goal = goal.repeat_interleave(population, dim=0)
        proposals = []
        # The time embedding and AdaLN weights are shared across the population.
        horizon = self.cfg.horizon
        remaining = torch.arange(horizon, 0, -1, device=goal.device) / horizon
        steps = torch.arange(self.flow_steps, device=goal.device) / self.flow_steps
        h, s = torch.meshgrid(remaining, steps, indexing="ij")
        for index, schedule in enumerate(torch.stack((s, h), dim=-1)):
            chunk = noise[:, :, index].flatten(0, 1)
            for time in schedule:
                _, velocity = self._predict(history, goal=goal, noisy=chunk, times=time[None])
                chunk = chunk + velocity / self.flow_steps
            proposal = chunk[:, :TICS].flatten(1)
            if not self.paper:
                proposal = _bound(proposal)
            proposals.append(proposal)
            if index + 1 < horizon:
                _, history = self._advance(history, self._normalize(self._legal(proposal)))
        return torch.stack(proposals, dim=1).unflatten(0, (-1, population))

    @torch.inference_mode(False)
    @torch.no_grad()
    def plan(self, inputs: Inputs, candidates: int, generator: torch.Generator) -> Plan:
        """Keep the best executable iterate per sample, including iteration zero."""
        if candidates < 1:
            raise ValueError("Expected at least one candidate")
        history = self._history(inputs, 1)
        goal = self.encoder(inputs.goal)
        width = max(1, self.candidate_chunk_size // len(goal))

        def chunks(values):
            for chunk in values.split(width, dim=1):
                yield history.repeat_interleave(chunk.size(1), dim=0), chunk

        def score(legal):
            return torch.cat([self._cost(h, goal, self._normalize(c)) for h, c in chunks(legal)], dim=1)

        # Draw in the original time-major order, independently of the chunk size.
        noise = torch.stack([
            torch.randn(len(goal) * candidates, CHUNK, COMMAND, device=goal.device, generator=generator)
            for _ in range(self.cfg.horizon)
        ], dim=1).unflatten(0, (len(goal), candidates))
        sampled = torch.cat([self._sample(h, goal, z) for h, z in chunks(noise)], dim=1)
        best = self._legal(sampled)
        costs = score(best)
        if not self.refine_steps:
            return Plan(best, costs)

        # Appendix A.1 Adam on continuous plans only. No model gradient is stored.
        # Doom uses per-channel bounds and unpenalized scores after quantization.
        current = sampled
        m, v = torch.zeros_like(current), torch.zeros_like(current)
        for i in range(1, self.refine_steps + 1):
            with torch.enable_grad():
                gradients = []
                for (h, c), initial in zip(chunks(current), sampled.split(width, dim=1), strict=True):
                    plan = c.detach().requires_grad_()
                    penalty = 0.01 * (plan - initial).square().sum((-2, -1))
                    objective = self._cost(h, goal, plan) + penalty
                    gradients.append(torch.autograd.grad(objective.sum(), plan)[0])
                grad = torch.cat(gradients, dim=1)
            # The reference planner clips the population gradient jointly.
            norm = torch.linalg.vector_norm(grad, dim=None if self.paper else (-2, -1), keepdim=True)
            grad = grad * (10 / norm.clamp_min(10))
            m.lerp_(grad, 0.1)
            v.mul_(0.999).addcmul_(grad, grad, value=0.001)
            denom = (v / (1 - 0.999 ** i)).sqrt() + 1e-8
            current = current - 0.05 * (m / (1 - 0.9 ** i)) / denom
            current = current.clamp(-3, 3) if self.paper else _bound(current)
            legal = self._legal(current)
            new_costs = score(legal)
            better = new_costs < costs
            best = torch.where(better[..., None, None], legal, best)
            costs = torch.where(better, new_costs, costs)
        return Plan(best, costs)
