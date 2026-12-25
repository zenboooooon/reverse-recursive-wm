"""Blockwise reverse diffusion: t=20 -> 16 -> 12 -> 8 -> 4. Each A carries four commands."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from axes_c4 import Model
from axes_cb import mlp
from axes_dino import install
from axes_gru_joint import replace_dynamics
from axes_local import head
from axes_reverse_wm import HIDDEN, STEPS, Bridge, ReverseTransformerWM, fixed_forward
from axes_temporal_rank import temporal_rank
from axes_tgru import TimeGRU
from e1_fixed10 import normalize


class StackedReverse(ReverseTransformerWM):
    """Causal prefix layers followed by the original last-token readout block."""

    def __init__(self, width, schedule, depth):
        super().__init__(width, schedule)
        if depth < 1:
            raise ValueError(depth)
        self.prefix = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width,
                4,
                dim_feedforward=256,
                activation="gelu",
                dropout=0.0,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(depth - 1)
        )
        self.register_buffer(
            "causal",
            torch.ones(len(schedule) + 1, len(schedule) + 1, dtype=torch.bool).triu(1),
            persistent=False,
        )

    def correction_from_tokens(self, tokens):
        n = tokens.size(1)
        for layer in self.prefix:
            tokens = layer(tokens, src_mask=self.causal[:n, :n])
        return super().correction_from_tokens(tokens)


class BlockBridge(Bridge):
    def __init__(self, width, depth=1):
        nn.Module.__init__(self)
        self.width = width
        self.reverse = StackedReverse(width, [80, 60, 40, 20], depth)
        self.reverse.direct_prediction = True
        self.endpoint = nn.Linear(width, width, bias=False)
        self.time = nn.Embedding(STEPS + 1, width)
        self.denoiser = nn.Sequential(nn.Linear(2 * width, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, width))

    def check(self, s, g, t):
        assert s.ndim == 2 and s.shape == g.shape and s.size(1) == self.width and 0 <= t < float("inf")

    @staticmethod
    def compact(z):
        return z


class BlockWM(nn.Module):
    def __init__(self, slot, depth=1, *, device="cuda"):
        super().__init__()
        assert slot in (32, 64)
        # The source step-0 C4 was generated with this same seed and vocabulary.
        torch.manual_seed(17)
        e = Model("C4", json.loads(Path("inputs/vocab.json").read_text()))
        e.requires_grad_(False).eval()
        self.encoder = e
        self.slot = slot
        w = 384 + 4 * slot
        if slot != 32:
            e.slot = slot
            e.latent_width = w
            e.mask = torch.block_diag(*[torch.ones(1, n) for n in (128, 4 * slot, 256)])
            e.out[1] = mlp(512, 256, slot)
            e.readout = mlp(slot, 128, 4 * sum(e.sizes))
            e.idm = mlp(w * 3, 384, 4 * sum(e.sizes))
        torch.manual_seed(17)
        replace_dynamics(e, no_dyn_history=True)
        e.time_ranking = True
        e.requires_grad_(True)
        e.time.requires_grad_(False)
        install(e, rgb_only=True)
        self.local_head = head(16)
        self.tgru = TimeGRU(latent_width=w)
        self.bridge = BlockBridge(w, depth)
        self.to(device)

    def encode(self, f, a):
        # Dense sliding windows are used only for the real encoder auxiliaries.
        n = len(f)
        assert f.shape[1:3] == (24, 3) and a.shape[1:] == (24, 4, 4)
        e = self.encoder
        pos = torch.arange(21, device=f.device)[:, None] + torch.arange(4, device=f.device)
        v = e.visual(f.flatten(0, 1)).unflatten(0, (n, 24))
        z, g = e.fuse(v[:, pos].flatten(0, 1), normalize(a)[:, pos].flatten(0, 1))
        return z.float().view(n, 21, -1), g.float().view(n, 21, -1)

    def decode(self, path, st=False, freeze=False):
        x = path[:, 1:, 128:-256].reshape(len(path), -1, self.slot)
        e = self.encoder
        logits = fixed_forward(e.readout, x) if freeze else e.readout(x)
        fields = logits.float().unflatten(-1, (4, sum(e.sizes))).split(e.sizes, -1)
        commands = []
        for k, field in enumerate(fields):
            v = getattr(e, f"v{k}").float()
            val = v[field.argmax(-1)]
            if st:
                soft = field.softmax(-1) @ v
                val = val + (soft - soft.detach())
            commands.append(val)
        return torch.stack(commands, -1), fields

    def sample(self, start, goal, temp, rng):
        path, _ = self.bridge(start, goal, temp, rng)
        return path, self.decode(path)[0].long()

    def local_input(self, path, cmd):
        d = path[..., -256:]
        return torch.cat([d[:, :-1], normalize(cmd).reshape(len(d), 5, 64), d[:, 1:]], -1)

    def gen_local(self, z, rng):
        path, _ = self.bridge(z[:, 0].detach(), z[:, -1].detach(), rng=rng)
        cmd, _ = self.decode(path, True, True)
        return F.softplus(-fixed_forward(self.local_head, self.local_input(path, cmd))).mean()

    def dynamics(self, x, a):
        m = self.encoder.long_gru
        h = m.init(x)
        v = torch.zeros_like(h)
        vs = []
        ps = []
        for j, c in enumerate(a.unbind(1), 1):
            h = m.gru(torch.cat([c, v], 1), h)
            v = F.normalize(m.direction(h), dim=-1)
            vs.append(v)
            if j in (8, 20):
                ps.append(m.endpoint(h))
        return torch.stack(vs, 1), torch.stack(ps, 1)

    def objective(self, z, a, rng=None):
        assert z.shape[1] == 21
        enc = self.encoder
        blocks = z[:, ::4]
        labels = a[:, 4:]
        path, base = self.bridge(blocks[:, 0], blocks[:, -1], rng=rng)
        target = blocks[:, 1:-1].detach()
        metrics = {"diffusion": self.bridge.diffusion_loss(base, target, rng)}
        for k, p, y in zip(
            "TAD",
            path[:, 1:-1].split([128, 4 * self.slot, 256], 2),
            target.split([128, 4 * self.slot, 256], 2),
        ):
            metrics[k] = F.mse_loss(p, y)
        cmds, fields = self.decode(path, True)
        ce = 0.0
        for k, field in enumerate(fields):
            v = getattr(enc, f"v{k}")
            y = labels[:, :16, ..., k].flatten().contiguous()
            ids = torch.searchsorted(v, y).clamp_max(len(v) - 1)
            ce = (
                ce
                + F.cross_entropy(field[:, :16].reshape(-1, len(v)), ids.masked_fill(v[ids] != y, -100))
                * 0.25
            )
        metrics["action"] = ce
        _, p = self.dynamics(path[:, 0, -256:], normalize(cmds))
        metrics["transition"] = 0.5 * F.mse_loss(p[:, 0], path[:, 2, -256:]) + F.mse_loss(
            p[:, 1], path[:, -1, -256:]
        )
        loss = sum(metrics.values())
        with torch.no_grad():
            exact = (cmds == labels).flatten(2).all(-1).float()
            metrics.update(
                loss=loss,
                pred16_exact=exact[:, :16].mean(),
                goal4_exact=exact[:, 16:].mean(),
                block_exact=exact[:, :16].reshape(len(z), 4, 4).prod(-1).mean(),
            )
            if not self.training:
                metrics["real_exact"] = (
                    (self.decode(blocks)[0] == labels).flatten(2).all(-1).float().mean()
                )
                metrics["time_rank_acc"] = temporal_rank(path, goal_only=True)[1].mean()
        return loss, {k: v.detach() for k, v in metrics.items()}

    def local_real(self, z, a, branch):
        e = self.encoder
        d = z[:, ::4, -256:]
        x, y = d[:, :-1], d[:, 1:]
        u = normalize(a[:, 4:]).reshape(len(a), 5, 64)

        def loss(g, b, mask=None):
            valid = (g != b).any(-1)
            if mask is not None:
                valid = valid & mask
            good, bad = self.local_head(torch.cat([g, b])).squeeze(-1).chunk(2)

            def avg(v):
                return (valid * v).sum() / valid.sum().clamp_min(1)

            return avg(F.softplus(bad - good) + 0.25 * (F.softplus(-good) + F.softplus(bad))), avg(
                (good > bad).float()
            )

        real = torch.cat([x, u, y], 2)
        j = (torch.arange(1, 6, device=a.device) + torch.randint(1, 6, (5,), device=a.device)) % 6
        pairs = [
            loss(real, torch.cat([x, c, t], 2))
            for c, t in [(u.roll(1, 0), y), (u, d[:, j]), (u, y.roll(1, 0))]
        ]
        f0, f1, ba = branch
        n, k = f1.shape[:2]
        with torch.autocast("cuda", torch.bfloat16, enabled=z.is_cuda):

            def obs(f, h):
                return e.fuse(e.visual(f.flatten(0, 1)).reshape(len(f), 4, 256, 512), normalize(h))[0][
                    :, -256:
                ]

            before = obs(f0, ba[:, 0, :4])
            after = obs(f1.flatten(0, 1), ba[:, :, 4:].flatten(0, 1)).reshape(n, k, 256)
        # D has no history input. Swapping D is exactly swapping the four observation frames.
        cmd = normalize(ba[:, :, 4:]).reshape(n, k, 64)
        prefix = torch.cat([before[:, None].expand(-1, k, -1), cmd], 2)
        pairs.append(
            loss(
                torch.cat([prefix, after], 2),
                torch.cat([prefix, after.roll(1, 1)], 2),
                (cmd != cmd.roll(1, 1)).any(-1),
            )
        )
        return torch.stack([p[0] for p in pairs]).mean(), pairs[-1][1]

    def forward_real(self, z, a):
        from axes_gru import direction

        n = len(z)
        u = normalize(a[:, 4:])
        time_loss = F.mse_loss(self.tgru(z[:, 0], u), z[:, 1:, :128].detach())
        d = z[:, :, -256:]
        idx = (
            torch.arange(n, device=a.device)[:, None] + torch.randint(1, n, (n, 20), device=a.device)
        ) % n
        neg = u[idx, torch.arange(20, device=a.device)]
        v, p = self.dynamics(d[:, 0].repeat(2, 1), torch.cat([u, neg]))
        good, bad = p.chunk(2)
        target = d[:, [8, 20]].detach()
        err = (good - target).square().mean(2)
        rank = F.softplus((err[:, 1] - (bad[:, 1] - target[:, 1]).square().mean(1)) / 0.01).mean()
        return time_loss, err[:, 1].mean() + 0.5 * err[:, 0].mean() + 0.1 * rank + 0.1 * direction(
            v[:n], d.detach()
        )
