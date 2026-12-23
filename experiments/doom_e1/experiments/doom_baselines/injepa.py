"""InJepa for the common Doom interface (Zhou et al., arXiv:2610.23896v2).

One latent vector per image replaces the frozen spatial grid. The shared
encoder learns with SIGReg. Each of the four tics has its own motion classes
and Bernoulli buttons. The caller executes the whole selected branch.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .common import Batch, Config, Encoder, Inputs, Plan, quantize, sigreg

_FEEDBACK = ("full", "action", "posthoc", "proposal")
_LOG2 = math.log(2)
_EPS = 1e-6


def _mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(inputs), nn.Linear(inputs, hidden),
                         nn.GELU(), nn.Linear(hidden, outputs))


def _windows(sequence: Tensor, length: int) -> Tensor:
    """Return [B * H, history, D] teacher-forced contexts."""
    return sequence.unfold(1, length, 1).movedim(-1, -2).flatten(0, 1)


def _l1(x: Tensor, y: Tensor) -> Tensor:
    return (x.float() - y.float()).abs().mean(-1)


def _relative_error(intent: Tensor, before: Tensor, after: Tensor) -> Tensor:
    """Appendix C.3, Eq. 20. A zero request can't earn zero cost."""
    requested = _l1(intent, before)
    ratio = _l1(intent, after) / requested.clamp_min(_EPS)
    return torch.where(requested > _EPS, ratio, ratio.clamp_min(1))


class _Memory(nn.Module):
    """Give state and action tokens the same age and distinct record types."""

    def __init__(self, cfg: Config, goal: bool):
        super().__init__()
        self.types = nn.Parameter(torch.randn(3 if goal else 2, cfg.dim) * 0.02)
        age = torch.arange(cfg.history - 1, -1, -1)[:, None]
        phase = age * 10000 ** (-torch.arange(0, cfg.dim, 2) / cfg.dim)
        self.register_buffer("ages", torch.stack((phase.sin(), phase.cos()), -1).flatten(1))

    def forward(self, states: Tensor, actions: Tensor, goal: Tensor | None = None) -> Tensor:
        records = torch.stack((states, actions), 2) + self.types[:2] + self.ages[:, None, :]
        tokens = records.flatten(1, 2)
        if goal is not None:
            tokens = torch.cat((tokens, goal[:, None] + self.types[2]), 1)
        return tokens


class _Readout(nn.Module):
    """Cross attention for the single latent query in the Doom encoder."""

    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.dim
        self.norm = nn.LayerNorm(d)
        self.cross = nn.MultiheadAttention(d, cfg.heads, batch_first=True)
        self.ff = _mlp(d, 3 * d, d)

    def forward(self, query: Tensor, memory: Tensor) -> Tensor:
        update, _ = self.cross(self.norm(query)[:, None], memory, memory, need_weights=False)
        query = query + update[:, 0]
        return query + self.ff(query)


class _Proposal(nn.Module):
    """Q, with a context-conditioned prior and a training-only posterior."""

    def __init__(self, cfg: Config):
        super().__init__()
        d, latent = cfg.dim, min(128, cfg.dim)
        self.memory = _Memory(cfg, goal=True)
        self.query = nn.Parameter(torch.randn(1, d) * 0.02)
        self.summary = _Readout(cfg)
        self.prior = _mlp(d, d, 2 * latent)
        self.posterior = _mlp(2 * d, d, 2 * latent)
        nn.init.zeros_(self.prior[-1].weight)
        nn.init.zeros_(self.prior[-1].bias)
        nn.init.normal_(self.posterior[-1].weight, std=1e-3)
        nn.init.zeros_(self.posterior[-1].bias)
        self.state = nn.Linear(d, d)
        self.layers = nn.ModuleList(_Readout(cfg) for _ in range(6))
        self.inject = nn.ModuleList(nn.Linear(latent, d) for _ in self.layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))

    def condition(self, states: Tensor, actions: Tensor, goal: Tensor):
        memory = self.memory(states, actions.detach(), goal)
        summary = self.summary(self.query.expand(len(states), -1), memory)
        u, v = self.prior(summary).float().chunk(2, -1)
        mean = 5 * torch.tanh(u / 5)
        std = (_LOG2 * torch.tanh(v / _LOG2)).exp()
        return memory, summary, mean, std

    def sample_posterior(self, summary: Tensor, target: Tensor, mean: Tensor, std: Tensor):
        u, v = self.posterior(torch.cat((summary, target), -1)).float().chunk(2, -1)
        # Posterior mean = mean + std * delta, posterior std = std * exp(omega).
        delta = 4 * torch.tanh(u / 4)
        omega = _LOG2 * torch.tanh(v / _LOG2)
        xi = mean + std * (delta + omega.exp() * torch.randn_like(delta))
        kl = 0.5 * (delta.square() + (2 * omega).expm1() - 2 * omega).mean()
        return xi, kl

    def forward(self, current: Tensor, memory: Tensor, xi: Tensor) -> Tensor:
        query = self.state(current)
        for layer, inject in zip(self.layers, self.inject):
            query = layer(query + inject(xi), memory)
        return self.out(query)


class _Realizer(nn.Module):
    """G. Factorize each tic's command into three categorical axes and six bits."""

    sizes = (255, 255, 256, 6)
    scales = (127, 127, 128)

    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.dim
        self.proj = nn.Linear(4 * d, d)
        self.token = nn.Parameter(torch.randn(1, d) * 0.02)
        self.layers = nn.Sequential(*(
            nn.TransformerEncoderLayer(d, cfg.heads, 3 * d, dropout=0, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(3)
        ))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * sum(self.sizes)))

    def forward(self, current: Tensor, desired: Tensor, previous: Tensor) -> Tensor:
        delta = desired - current
        x = self.proj(torch.cat((current, delta, current * delta, previous), -1))
        tokens = torch.stack((self.token.expand_as(x), x), dim=1)
        return self.out(self.layers(tokens)[:, 0]).unflatten(-1, (4, sum(self.sizes)))

    @classmethod
    def decode(cls, logits: Tensor) -> Tensor:
        *axes, bits = logits.split(cls.sizes, -1)
        motion = [(axis.argmax(-1, keepdim=True) - scale) / scale
                  for axis, scale in zip(axes, cls.scales)]
        return quantize(torch.cat((*motion, (bits > 0).float()), -1).flatten(-2))

    @classmethod
    def loss(cls, logits: Tensor, actions: Tensor) -> Tensor:
        *axes, bits = logits.split(cls.sizes, -1)
        target = actions.unflatten(-1, (4, 9))
        motion = []
        for i, (axis, scale) in enumerate(zip(axes, cls.scales)):
            label = (target[..., i] * scale).round().long() + scale
            motion.append(F.cross_entropy(axis.flatten(0, 1), label.flatten()))
        return torch.stack(motion).mean() + F.binary_cross_entropy_with_logits(bits, target[..., 3:])


class _Consequence(nn.Module):
    """F receives the four most recent states and their departure actions."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.memory = _Memory(cfg, goal=False)
        self.layers = nn.ModuleList(_Readout(cfg) for _ in range(6))
        self.out = _mlp(cfg.dim, 3 * cfg.dim, cfg.dim)

    def forward(self, states: Tensor, departures: Tensor) -> Tensor:
        memory = self.memory(states, departures)
        query = states[:, -1]
        for layer in self.layers:
            query = layer(query, memory)
        return self.out(query)


class InJepa(nn.Module):
    """Table 8 feedback variants share the same parameters."""

    def __init__(self, cfg: Config, *, feedback: str = "full", consistency: float = 1.0):
        super().__init__()
        if feedback not in _FEEDBACK or not math.isfinite(consistency) or consistency < 0:
            raise ValueError("Invalid InJepa feedback mode or consistency weight")
        self.cfg = cfg
        if cfg.profile == "paper":
            raise ValueError("Use profiles.make_model to load the frozen spatial encoder")
        self.feedback = feedback
        self.consistency = consistency
        self.encoder = Encoder(cfg)
        d = cfg.dim
        self.action = nn.Sequential(nn.Linear(36, 4 * d), nn.SiLU(), nn.Linear(4 * d, d))
        self.q = _Proposal(cfg)
        self.g = _Realizer(cfg)
        self.f = _Consequence(cfg)

    def loss(self, batch: Batch) -> dict[str, Tensor]:
        """One-step supervision at every departure in a five- or ten-step window."""
        n, horizon = self.cfg.history, batch.actions.size(1)
        observed = self.encoder(torch.cat((batch.inputs.frames, batch.future), 1))
        embedded = self.action(torch.cat((batch.inputs.past, batch.actions), 1))
        states = _windows(observed[:, :-1], n)
        arrivals = _windows(embedded[:, :-1], n)
        departures = _windows(embedded[:, 1:], n)
        current = states[:, -1]
        target = observed[:, n:].flatten(0, 1)
        goal = observed[:, -1].repeat_interleave(horizon, 0)

        memory, summary, mean, std = self.q.condition(states, arrivals, goal)
        xi, kl = self.q.sample_posterior(summary, target.detach(), mean, std)
        proposal = self.q(current, memory, xi)
        rec = math.sqrt(2) * F.l1_loss(proposal, target.detach()) + _LOG2 / 2
        pred = F.mse_loss(self.f(states, departures), target.detach())

        # One G pass for local, goal and QG. QG trains only G and the action embedding.
        logits = self.g(torch.cat((current, current, current.detach())),
                        torch.cat((target, goal, proposal.detach())),
                        arrivals[:, -1].repeat(3, 1))
        labels = quantize(batch.actions.flatten(0, 1))
        local, end, qg = (self.g.loss(part, labels) for part in logits.chunk(3))
        reg = sigreg(observed)
        loss = rec + 0.05 * kl + pred + 0.1 * local + 0.05 * end + 0.1 * qg + 0.04 * reg
        return {"loss": loss, "reconstruction": rec, "kl": kl, "prediction": pred,
                "g_local": local, "g_goal": end, "qg": qg, "sigreg": reg}

    def _advance(self, states: Tensor, arrivals: Tensor, action: Tensor):
        # Drop the oldest arrival to align the departure of every state,
        # including the newly chosen command leaving the last state.
        departures = torch.cat((arrivals[:, 1:], self.action(action)[:, None]), 1)
        next_state = self.f(states, departures)
        return torch.cat((states[:, 1:], next_state[:, None]), 1), departures

    def rollout(self, inputs: Inputs, actions: Tensor) -> Tensor:
        """Apply F to external branches without any access to the goal."""
        b, k, h, width = actions.shape
        if width != 36 or b != len(inputs.frames) or h < 1 or k < 1:
            raise ValueError("Expected [B,K,H,36] actions with K,H > 0")
        states = self.encoder(inputs.frames).repeat_interleave(k, 0)
        arrivals = self.action(inputs.past).repeat_interleave(k, 0)
        predictions = []
        for step in actions.flatten(0, 1).unbind(1):
            states, arrivals = self._advance(states, arrivals, step)
            predictions.append(states[:, -1])
        return torch.stack(predictions, 1).reshape(b, k, h, -1)

    def score(self, inputs: Inputs, actions: Tensor) -> Tensor:
        """Appendix B.3, ACC supplied-action benchmark uses F alone."""
        endpoint = self.rollout(inputs, actions)[:, :, -1]
        return _l1(endpoint, self.encoder(inputs.goal)[:, None])

    @torch.no_grad()
    def plan(self, inputs: Inputs, candidates: int, generator: torch.Generator) -> Plan:
        """Sample a single intention variable per branch, held fixed throughout."""
        if candidates < 1:
            raise ValueError("candidates must be positive")
        states = self.encoder(inputs.frames)
        arrivals = self.action(inputs.past)
        goal = self.encoder(inputs.goal)
        memory, _, mean, std = self.q.condition(states, arrivals, goal)
        b, k, h = len(states), candidates, self.cfg.horizon
        noise = torch.randn(b, k, mean.size(-1), generator=generator, device=mean.device)
        xi = (mean[:, None] + std[:, None] * noise).flatten(0, 1)
        start = _l1(states[:, -1], goal).clamp_min(_EPS)
        states, arrivals, memory = (x.repeat_interleave(k, 0) for x in (states, arrivals, memory))
        previous = arrivals[:, -1]
        intent = states[:, -1]
        sequence, errors = [], []
        for _ in range(h):
            before = states[:, -1]
            state_q = before if self.feedback == "full" else intent
            state_g = before if self.feedback in ("full", "action") else intent
            intent = self.q(state_q, memory, xi)
            action = self.g.decode(self.g(state_g, intent, previous))
            sequence.append(action)
            if self.feedback == "proposal":
                previous = self.action(action)
                continue
            # In posthoc mode F runs alongside Q/G for scoring only.
            states, arrivals = self._advance(states, arrivals, action)
            previous = arrivals[:, -1]
            errors.append(_relative_error(intent, before, states[:, -1]))

        if self.feedback == "proposal":
            costs = _l1(intent.reshape(b, k, -1), goal[:, None])
        else:
            terminal = _l1(states[:, -1].reshape(b, k, -1), goal[:, None])
            worst = torch.stack(errors, 1).amax(1).reshape(b, k)
            costs = terminal / start[:, None] + self.consistency * worst
        return Plan(torch.stack(sequence, 1).reshape(b, k, h, 36), costs)
