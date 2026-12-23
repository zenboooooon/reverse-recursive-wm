"""InJePA with an unpooled frozen grid for the Doom goal-image task.

Independent implementation of Zhou et al., arXiv:2610.23896v2, Appendix C.
Architecture checked against zhuxun132/InJepa at 50e00404272b6044a50aa0c3e68cb71123ae9838
(injepa/j2j/proposal, spatial_intact.py and weights/injepa/e12_training_config.json).
All four incoming history records are valid by construction in the E1 windows.
"""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .common import Batch, Config, Inputs, Plan, quantize
from .injepa import _EPS, _FEEDBACK, _LOG2, _Realizer


def _ff_width(d: int) -> int:
    # Table 6 uses 768 -> 2048. Retain a small configuration for CPU tests.
    return 8 * d // 3


def _positions(grid: Tensor) -> Tensor:
    count, d = grid.shape[-2:]
    side = math.isqrt(count)
    if side * side != count:
        raise ValueError("Expected a square grid with no CLS or register tokens")
    freq = 10000 ** (-torch.arange(d // 4, device=grid.device, dtype=torch.float64) / (d // 4))
    phase = torch.arange(side, device=grid.device)[:, None] * freq
    axis = torch.cat((phase.sin(), phase.cos()), dim=-1)
    return torch.cat((axis.repeat_interleave(side, 0), axis.repeat(side, 1)), -1).to(grid.dtype)


def _ages(cfg: Config) -> Tensor:
    t = torch.arange(cfg.history - 1, -1, -1, dtype=torch.float64)
    freq = 10000 ** (-torch.arange(0, cfg.dim, 2, dtype=torch.float64) / cfg.dim)
    phase = t[:, None] * freq
    return torch.stack((phase.sin(), phase.cos()), -1).flatten(1).float()


def _block(module: nn.Module, *inputs: Tensor) -> Tensor:
    if module.training and torch.is_grad_enabled():
        # For Doom we supervise all departures in each window at once.
        return checkpoint(module, *inputs, use_reentrant=False)
    return module(*inputs)


class _BoundedNorm(nn.LayerNorm):
    """Section C.1 uses a bounded learned gain throughout Q."""

    def __init__(self, d: int):
        super().__init__(d, eps=1e-4)
        nn.init.constant_(self.weight, 2 * math.atanh(0.5))

    def forward(self, x: Tensor) -> Tensor:
        gain = 2 * torch.tanh(self.weight * 0.5)
        return F.layer_norm(x, self.normalized_shape, gain, self.bias, self.eps)


class _CosineAttention(nn.Module):
    """Q attention with bounded logits and bounded per-head RMS of values."""

    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.dim
        self.heads = cfg.heads
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, d * 2)
        self.out = nn.Linear(d, d)
        self.temp = nn.Parameter(torch.full((cfg.heads,), math.log(0.3072 / (2 - 0.3072))))

    def forward(self, query: Tensor, memory: Tensor) -> Tensor:
        q = self.q(query).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        k, v = self.kv(memory).unflatten(-1, (2, self.heads, -1)).permute(2, 0, 3, 1, 4)
        d = q.shape[-1]
        dtype = q.dtype
        q, k, v = q.float(), k.float(), v.float()
        q = q * (q.square().sum(-1, keepdim=True) + d * 1e-4).rsqrt()
        k = k * (k.square().sum(-1, keepdim=True) + d * 1e-4).rsqrt()
        v = v * (1 + v.square().mean(-1, keepdim=True) / 4).rsqrt()
        q = q * (2 * math.sqrt(d) * self.temp.sigmoid())[None, :, None, None]
        out = F.scaled_dot_product_attention(q.to(dtype), k.to(dtype), v.to(dtype),
                                             scale=1., dropout_p=0.1 if self.training else 0.)
        return self.out(out.transpose(1, 2).flatten(2))


class _QBlock(nn.Module):
    """A decoder layer or a learned single-query summary of a spatial memory."""

    def __init__(self, cfg: Config, layer: int):
        super().__init__()
        d, ff = cfg.dim, _ff_width(cfg.dim)
        self.scale = (4 * layer if layer else 2) ** -0.5
        self.summary = layer == 0
        if self.summary:
            self.query = nn.Parameter(torch.empty(1, 1, d))
            self.memory_norm = _BoundedNorm(d)
        else:
            self.noise = nn.Linear(128, d)
            self.attn = _CosineAttention(cfg)
            self.first = _BoundedNorm(d)
            self.second = _BoundedNorm(d)
        self.cross = _CosineAttention(cfg)
        self.dropout = nn.Dropout(0.1)
        self.feed = nn.Sequential(_BoundedNorm(d), nn.Linear(d, ff), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(ff, d), nn.Dropout(0.1))

    def forward(self, memory: Tensor, x: Tensor | None = None, xi: Tensor | None = None) -> Tensor:
        if self.summary:
            x = self.query.expand(len(memory), -1, -1)
            q, memory = x, self.memory_norm(memory)
        else:
            x = x + self.scale * self.noise(xi)[:, None]
            q = self.first(x)
            x = x + self.scale * self.dropout(self.attn(q, q))
            q = self.second(x)
        x = x + self.scale * self.dropout(self.cross(q, memory))
        x = x + self.scale * self.feed(x)
        return x[:, 0] if self.summary else x


def _gaussian_head(inputs: int, d: int) -> nn.Sequential:
    return nn.Sequential(_BoundedNorm(inputs), nn.Linear(inputs, d), nn.GELU(), nn.Linear(d, 256))


class _Q(nn.Module):
    """The context and latent variable are fixed for one complete planning round."""

    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.dim
        self.project = nn.Linear(d, d)
        self.types = nn.Parameter(torch.empty(6, d))
        self.register_buffer("ages", _ages(cfg))
        self.register_buffer("record", torch.tensor([0] * (cfg.history - 1) + [2]))
        self.summary = _QBlock(cfg, 0)
        self.future = _QBlock(cfg, 0)
        self.prior = _gaussian_head(d, d)
        self.posterior = _gaussian_head(2 * d, d)
        self.state = nn.Linear(d, d)
        self.noise = nn.Linear(128, d)
        self.layers = nn.ModuleList(_QBlock(cfg, i + 1) for i in range(6))
        self.out = nn.Sequential(_BoundedNorm(d), nn.Linear(d, d))

    def condition(self, states: Tensor, arrivals: Tensor, goal: Tensor, pos: Tensor):
        facts = (self.project(states) + pos + self.ages[:, None] + self.types[self.record, None])
        commands = self.project(arrivals.detach()) + self.ages + self.types[self.record + 1]
        memory = torch.cat((facts, commands[:, :, None]), dim=2).flatten(1, 2)
        memory = torch.cat((memory, self.project(goal) + pos + self.types[4]), dim=1)
        summary = self.summary(memory)
        u, v = self.prior(summary).float().chunk(2, -1)
        mean = 5 * torch.tanh(u / 5)
        std = (_LOG2 * torch.tanh(v / _LOG2)).exp()
        return F.layer_norm(memory, (memory.shape[-1],), eps=1e-4), summary, mean, std

    def sample_posterior(self, target: Tensor, pos: Tensor, summary: Tensor, mean: Tensor, std: Tensor):
        # Recurrent Q is trained with a single next-state target at age 1.
        future = self.future(self.project(target) + pos + self.ages[-2])
        u, v = self.posterior(torch.cat((summary, future), -1)).float().chunk(2, -1)
        delta = 4 * torch.tanh(u / 4)
        omega = _LOG2 * torch.tanh(v / _LOG2)
        xi = mean + std * (delta + omega.exp() * torch.randn_like(delta))
        kl = (delta.square() + (2 * omega).expm1() - 2 * omega).mean() / 2
        return xi, kl

    def forward(self, current: Tensor, pos: Tensor, memory: Tensor, xi: Tensor) -> Tensor:
        state = self.state(current) + pos + self.types[5] + self.noise(xi)[:, None]
        for layer in self.layers:
            state = _block(layer, memory, state, xi)
        return self.out(state)


class _Action(nn.Module):
    """Pointwise projection followed by the shared A action embedding."""

    def __init__(self, d: int):
        super().__init__()
        self.projection = nn.Conv1d(36, 36, 1)
        self.embed = nn.Sequential(nn.Linear(36, 4 * d), nn.SiLU(), nn.Linear(4 * d, d))

    def forward(self, commands: Tensor) -> Tensor:
        x = self.projection(commands.reshape(len(commands), -1, 36).transpose(1, 2))
        return self.embed(x.transpose(1, 2)).reshape(*commands.shape[:-1], -1)


class _G(nn.Module):
    """Action token over the full grid, keeping four independent Doom ticcmds."""

    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.dim
        self.token = nn.Parameter(torch.empty(1, 1, d))
        self.project = nn.Linear(4 * d, d)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(d, cfg.heads, _ff_width(d), activation="gelu",
                                       dropout=0.1, batch_first=True, norm_first=True)
            for _ in range(3))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * sum(_Realizer.sizes)))

    def forward(self, current: Tensor, desired: Tensor, previous: Tensor, pos: Tensor) -> Tensor:
        delta = desired - current
        tokens = self.project(torch.cat((current, delta, current * delta,
                                         previous[:, None].expand_as(current)), -1)) + pos
        tokens = torch.cat((self.token.expand(len(tokens), -1, -1), tokens), 1)
        for layer in self.layers:
            tokens = _block(layer, tokens)
        return self.out(tokens[:, 0]).unflatten(-1, (4, sum(_Realizer.sizes)))


class _F(nn.Module):
    """Predict an unpooled next grid from states paired with departure actions."""

    def __init__(self, cfg: Config):
        super().__init__()
        d, ff = cfg.dim, _ff_width(cfg.dim)
        self.project = nn.Linear(d, d)
        self.register_buffer("ages", _ages(cfg))
        self.types = nn.Parameter(torch.empty(3, d))
        self.layers = nn.ModuleList(
            nn.TransformerDecoderLayer(d, cfg.heads, ff, activation="gelu", dropout=0.1,
                                       batch_first=True, norm_first=True)
            for _ in range(6))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ff), nn.LayerNorm(ff),
                                 nn.GELU(), nn.Linear(ff, d))

    def forward(self, history: Tensor, commands: Tensor, pos: Tensor) -> Tensor:
        visual = self.project(history) + self.ages[:, None] + pos + self.types[0]
        action = self.project(commands) + self.ages + self.types[1]
        memory = torch.cat((visual, action[:, :, None]), dim=2).flatten(1, 2)
        memory = F.layer_norm(memory, (memory.shape[-1],))
        query = (self.types[2] + pos).expand(len(history), -1, -1)
        for layer in self.layers:
            query = _block(layer, query, memory)
        return self.out(query)


def _distance(a: Tensor, b: Tensor) -> Tensor:
    return (a.float() - b.float()).abs().mean((-2, -1))


def _windows(x: Tensor, n: int) -> Tensor:
    return x.unfold(1, n, 1).movedim(-1, 2).flatten(0, 1)


class SpatialInJepa(nn.Module):
    """Frozen spatial encoder and jointly supervised Q/A/G/F for E1.

    At inference only the context, executed commands and one goal reach the
    model. Terminal L1 in score() is the F-only ranking protocol of App. B.3.
    """

    def __init__(self, cfg: Config, *, encoder: nn.Module, feedback: str = "full",
                 consistency: float = 1.0):
        super().__init__()
        if feedback not in _FEEDBACK or consistency < 0 or not math.isfinite(consistency):
            raise ValueError("Invalid feedback mode or consistency weight")
        self.cfg = cfg
        self.feedback = feedback
        self.consistency = consistency
        self.encoder = encoder.eval().requires_grad_(False)
        self.q = _Q(cfg)
        self.action = _Action(cfg.dim)
        self.g = _G(cfg)
        self.f = _F(cfg)
        self._initialize()

    @torch.no_grad()
    def _initialize(self):
        # Preserve pretrained features. The Doom run seed controls initialization
        # here instead of the original per-parameter seed ledger.
        for part in (self.q, self.action, self.g, self.f):
            for name, p in part.named_parameters():
                if p.ndim >= 2:
                    nn.init.trunc_normal_(p, std=0.02)
                elif name.endswith("bias"):
                    p.zero_()
        self.q.prior[-1].weight.zero_()
        nn.init.normal_(self.q.posterior[-1].weight, std=1e-3)
        nn.init.normal_(self.q.types, std=1e-6)
        for count, layers in ((2, self.g.layers), (3, self.f.layers)):
            for i, layer in enumerate(layers, 1):
                scale = math.sqrt(i * count)
                layer.self_attn.out_proj.weight.div_(scale)
                layer.linear2.weight.div_(scale)
                if count == 3:
                    layer.multihead_attn.out_proj.weight.div_(scale)

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    def _encode(self, frames: Tensor) -> Tensor:
        with torch.no_grad():
            grids = self.encoder(frames)
        if grids.shape[:-2] != frames.shape[:-3] or grids.shape[-1] != self.cfg.dim:
            raise ValueError("The frozen encoder must return [..., grid tokens, hidden width]")
        # Inference-only backbones may return inference tensors, which Linear
        # cannot save for the trainable Q/G/F backward pass.
        return grids.clone() if torch.is_grad_enabled() and torch.is_inference(grids) else grids

    def loss(self, batch: Batch) -> dict[str, Tensor]:
        """One posterior draw and one-step supervision per observed departure."""
        n, h = self.cfg.history, batch.actions.shape[1]
        grids = self._encode(torch.cat((batch.inputs.frames, batch.future), 1))
        pos = _positions(grids)
        actions = self.action(torch.cat((batch.inputs.past, batch.actions), 1))
        history = _windows(grids[:, :-1], n)
        arrivals = _windows(actions[:, :-1], n)
        departures = _windows(actions[:, 1:], n)
        current = history[:, -1]
        target = grids[:, n:].flatten(0, 1)
        goal = grids[:, -1].repeat_interleave(h, 0)

        memory, summary, mean, std = self.q.condition(history, arrivals, goal, pos)
        xi, kl = self.q.sample_posterior(target, pos, summary, mean, std)
        proposal = self.q(current, pos, memory, xi)
        rec = math.sqrt(2) * F.l1_loss(proposal.float(), target.float()) + _LOG2 / 2
        pred = F.mse_loss(self.f(history, departures, pos).float(), target.float())

        labels = quantize(batch.actions.flatten(0, 1))
        # The QG supervision path stops at the sampled proposal. Both Q and G
        # see only past actions when predicting the next observation/action.
        local, end, qg = (
            _Realizer.loss(self.g(current, desired, arrivals[:, -1], pos).float(), labels)
            for desired in (target, goal, proposal.detach()))
        total = rec + 0.05 * kl + pred + 0.1 * local + 0.05 * end + 0.1 * qg
        return {"loss": total, "reconstruction": rec, "kl": kl, "prediction": pred,
                "g_local": local, "g_goal": end, "qg": qg}

    def _advance(self, states: Tensor, arrivals: Tensor, command: Tensor, pos: Tensor):
        departures = torch.cat((arrivals[:, 1:], self.action(command)[:, None]), dim=1)
        new = self.f(states, departures, pos)
        return torch.cat((states[:, 1:], new[:, None]), 1), departures

    def rollout(self, inputs: Inputs, actions: Tensor) -> Tensor:
        """Return [B,K,H,P,D] predictions without using the goal."""
        b, k, h, width = actions.shape
        if width != 36 or b != len(inputs.frames) or k < 1 or h < 1:
            raise ValueError("Expected a nonempty [B,K,H,36] command tensor")
        states = self._encode(inputs.frames).repeat_interleave(k, 0)
        arrivals = self.action(inputs.past).repeat_interleave(k, 0)
        pos = _positions(states)
        future = []
        for command in actions.flatten(0, 1).unbind(1):
            states, arrivals = self._advance(states, arrivals, command, pos)
            future.append(states[:, -1])
        return torch.stack(future, dim=1).unflatten(0, (b, k))

    def score(self, inputs: Inputs, actions: Tensor) -> Tensor:
        terminal = self.rollout(inputs, actions)[:, :, -1]
        return _distance(terminal, self._encode(inputs.goal)[:, None])

    def _branches(self, states: Tensor, arrivals: Tensor, goal: Tensor,
                  pos: Tensor, memory: Tensor, xi: Tensor) -> Plan:
        b, k = xi.shape[:2]
        xi = xi.flatten(0, 1)
        initial = _distance(states[:, -1], goal).clamp_min(_EPS)
        states, arrivals, memory = (x.repeat_interleave(k, 0) for x in (states, arrivals, memory))
        intent, previous = states[:, -1], arrivals[:, -1]
        commands, errors = [], []
        for _ in range(self.cfg.horizon):
            before = states[:, -1]
            q_state = before if self.feedback == "full" else intent
            g_state = before if self.feedback in ("full", "action") else intent
            intent = self.q(q_state, pos, memory, xi)
            command = _Realizer.decode(self.g(g_state, intent, previous, pos))
            commands.append(command)
            if self.feedback == "proposal":
                previous = self.action(command)
                continue
            states, arrivals = self._advance(states, arrivals, command, pos)
            previous = arrivals[:, -1]
            requested = _distance(intent, before)
            ratio = _distance(intent, states[:, -1]) / requested.clamp_min(_EPS)
            errors.append(torch.where(requested > _EPS, ratio, ratio.clamp_min(1.)))

        if self.feedback == "proposal":
            costs = _distance(intent.unflatten(0, (b, k)), goal[:, None])
        else:
            terminal = _distance(states[:, -1].unflatten(0, (b, k)), goal[:, None])
            worst = torch.stack(errors, 1).amax(1).unflatten(0, (b, k))
            costs = terminal / initial[:, None] + self.consistency * worst
        return Plan(torch.stack(commands, 1).unflatten(0, (b, k)), costs)

    @torch.no_grad()
    def plan(self, inputs: Inputs, candidates: int, generator: torch.Generator) -> Plan:
        if candidates < 1:
            raise ValueError("Expected at least one candidate")
        grids = self._encode(torch.cat((inputs.frames, inputs.goal[:, None]), 1))
        states, goal = grids[:, :-1], grids[:, -1]
        pos = _positions(grids)
        arrivals = self.action(inputs.past)
        memory, _, mean, std = self.q.condition(states, arrivals, goal, pos)
        noise = torch.randn(len(mean), candidates, mean.shape[-1], device=mean.device, generator=generator)
        samples = mean[:, None] + std[:, None] * noise
        # Draw all K variables up front. Keep the hypothesis grid count bounded
        # without rerunning the vision backbone or resetting the RNG.
        chunks = [self._branches(states, arrivals, goal, pos, memory, xi)
                  for xi in samples.split(max(1, 8 // len(states)), dim=1)]
        return Plan(torch.cat([chunk.actions for chunk in chunks], 1),
                    torch.cat([chunk.costs for chunk in chunks], 1))
