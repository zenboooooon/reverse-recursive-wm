import torch
from torch import nn
from torch.nn import functional as F

from axes_cb import Model as C
from axes_cb import mlp
from e1_fixed10 import normalize


class Model(C):
    def __init__(self, kind, values=None, tics=4, slot=32):
        assert kind == "C4"
        super().__init__("C", values)
        self.kind = kind
        self.tics = tics
        self.slot = slot
        self.latent_width = 384 + 4 * slot
        if slot != 32:
            assert slot == 96 and tics == 12
            self.mask = torch.block_diag(*[torch.ones(1, n) for n in (128, 4 * slot, 256)])
            self.time = mlp(self.latent_width, 256, 10)
        if tics != 4:
            self.idm = mlp(3 * self.latent_width, 384, tics * sum(self.sizes))
        self.q = nn.Parameter(torch.randn(1, 6, 512) * 0.02)
        self.action = nn.Linear(4 * tics, 512)
        self.dyn_history = mlp(16 * tics, 128, 512)
        self.out[1] = mlp(512, 256, slot)
        self.readout = mlp(slot, 128, tics * sum(self.sizes))
        self.dyn = mlp(256 + 4 * tics, 384, 256)
        self.register_buffer(
            "blocked",
            torch.arange(4).repeat_interleave(256)[None, :] > torch.tensor([3, 0, 1, 2, 3, 3])[:, None],
        )

    def fuse(self, frames, history, attention=False):
        n = len(frames)
        patches = (frames + self.pos.to(frames.dtype)).flatten(1, 2)
        x, w = self.cross(
            self.q.expand(n, -1, -1), patches, patches, attn_mask=self.blocked, need_weights=attention
        )
        if attention:
            self.attention = w.detach().float().reshape(n, -1, 4, 16, 16).cpu()
        x = x + self.q

        def norm(v):
            return F.layer_norm(v.float(), (v.shape[-1],))

        t = norm(self.out[0](x[:, 0]))
        if getattr(self, "ta_only", False):

            def ta(a):
                return torch.cat((t, norm(self.out[1](a)).flatten(1)), -1)

            return ta(x[:, 1:] + self.action(history)), ta(x[:, 1:])

        def join(a, d):
            return torch.cat([t, norm(self.out[1](a)).flatten(1), norm(self.out[2](d))], -1)

        d = x[:, 5]
        if self.dyn_history is not None:
            d = d + self.dyn_history(history.flatten(1))
        z = join(x[:, 1:5] + self.action(history), d)
        g = join(x[:, 1:5], x[:, 5])
        return z, g

    def latent_objective(self, z, g, a, *, overlap_weight=0.1):
        t, u, d = self.mask
        if getattr(self, "time_ranking", False):
            from axes_temporal_rank import temporal_rank

            value, accuracy = temporal_rank(g, width=getattr(self, "time_dim", 128))
            ce = value.mean()
            order = ce.new_zeros(())
        else:
            i, j = torch.triu_indices(11, 11, 1, device=a.device)
            diff = ((g[:, j] - g[:, i]) * t).abs()
            labels = (j - i - 1).expand(len(a), -1)
            ce = F.cross_entropy(
                self.time(diff).transpose(1, 2),
                labels,
                weight=1 / torch.arange(10, 0, -1, device=a.device).float(),
            )
            order = F.smooth_l1_loss(
                diff.norm(dim=-1) / t.sum().sqrt(), (labels + 1).float().sqrt() * 0.45
            )
        x = torch.cat([z, g]) * u
        logits = self.idm(torch.cat([x[:, :-1], x[:, 1:], x[:, 1:] - x[:, :-1]], -1)).reshape(
            -1, sum(self.sizes)
        )
        action = 0.0
        for k, l in enumerate(logits.split(self.sizes, -1)):
            vals = getattr(self, "v" + str(k))
            y = a[:, 4:, :, k].flatten().repeat(2)
            inds = torch.searchsorted(vals, y).clamp_max(len(vals) - 1)
            action = action + F.cross_entropy(l, inds.masked_fill(vals[inds] != y, -100)) * 0.25
        # Slot j in state i corresponds to the action entering frame i+j.
        start = getattr(self, "time_dim", 128)
        slots = z[:, :, start : start + 4 * self.slot].reshape(len(z), 11, 4, self.slot)
        ix = torch.arange(11, device=a.device)[:, None] + torch.arange(4, device=a.device)
        labels = a[:, ix]
        hist = 0.0
        for k, l in enumerate(self.readout(slots).reshape(-1, sum(self.sizes)).split(self.sizes, -1)):
            vals = getattr(self, "v" + str(k))
            y = labels[..., k].flatten().contiguous()
            inds = torch.searchsorted(vals, y).clamp_max(len(vals) - 1)
            hist = hist + 0.25 * F.cross_entropy(l, inds.masked_fill(vals[inds] != y, -100))
        overlap = F.mse_loss(slots[:, :-1, 1:], slots[:, 1:, :3]) if overlap_weight else z.new_zeros(())
        if getattr(self, "ta_only", False):
            metrics = dict(time=ce, action=action, hist=hist, overlap=overlap, rank_acc=accuracy.mean())
            return 0.3 * ce + action + 0.25 * hist + overlap_weight * overlap, metrics
        z = z[:, :, -256:]
        if getattr(self, "gru_only", False):
            one = roll = z.new_zeros(())
        else:
            act = normalize(a[:, 4:])
            one = F.mse_loss(self.advance(z[:, :-1], act), z[:, 1:].detach())
            h = z[:, 0]
            rollout = []
            for cmd in act.unbind(1):
                h = self.advance(h, cmd)
                rollout.append(h)
            roll = F.mse_loss(torch.stack(rollout, 1), z[:, 1:].detach())
        spread = (0.5 - z.flatten(0, 1).std(0)).relu().mean()
        metrics = dict(
            time=ce,
            order=order,
            action=action,
            one=one,
            roll=roll,
            spread=spread,
            hist=hist,
            overlap=overlap,
        )
        if getattr(self, "time_ranking", False):
            metrics["rank_acc"] = accuracy.mean()
        loss = (
            0.3 * ce
            + order
            + action
            + one
            + 0.2 * roll
            + spread
            + 0.25 * hist
            + overlap_weight * overlap
        )
        return loss, metrics
