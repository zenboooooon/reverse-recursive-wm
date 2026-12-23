"""C4 paired search. Candidate i shares innovations across its two halves."""
import math
import torch
from torch.nn import functional as F
from axes_reverse_wm import Bridge, ReverseWM, compact, ReverseTransformerWM


class SharedBridge(Bridge):
    def __init__(self):
        super().__init__()
        self.reverse = ReverseTransformerWM(416, range(90, 49, -10))
        self.future = ReverseTransformerWM(416, range(90, 49, -10))

    def paired(self, start, goal, temperature=1., rng=None):
        self.check(start, goal, temperature)
        s, g = compact(start), compact(goal)
        cs, cg = s + self.endpoint(start), g + self.endpoint(goal)
        forward, backward, bases = [s], [g], []
        for i, fraction in enumerate(self.reverse.fractions):
            def predict(net, tokens, anchor, previous):
                x = torch.stack(tokens, 1) + net.position[:i+2]
                return torch.lerp(anchor, previous, fraction) + net.correction_from_tokens(x).float()

            left = predict(self.future, [cg, cs, *forward[1:]], g, forward[-1])
            right = predict(self.reverse, [cs, cg, *backward[1:]], s, backward[-1])
            base = torch.cat((left, right))
            bases.append(base)
            noise = torch.randn(s.shape, device=s.device, generator=rng) * math.sqrt(temperature)
            f, b = self.denoise(base, noise.repeat(2, 1)).chunk(2)
            forward.append(f)
            backward.append(b)
        mid = (f + b) * .5
        path = torch.stack([*forward[:-1], mid, *backward[-2::-1]], 1)
        return path, torch.stack(bases, 1), f, b

    def forward(self, start, goal, temperature=1., rng=None):
        return self.paired(start, goal, temperature, rng)[:2]


class SharedWM(ReverseWM):
    bridge_type = SharedBridge

    def training_path(self, z, rng):
        path, base, left, right = self.bridge.paired(z[:, 0], z[:, 10], rng=rng)
        target = compact(torch.cat((z[:, 1:6], z[:, 5:10].flip(1))))
        return path, dict(diffusion=self.bridge.diffusion_loss(base, target, rng, paired=True),
                          meet_mse=F.mse_loss(left, right))

    @torch.no_grad()
    def search(self, start, goal, candidates=4096, temperature=1., rng=None, chunk=256):
        """One site. Keep all paired candidates in sampling order for replay."""
        if start.shape != (1, 512) or goal.shape != start.shape or min(chunk, candidates) < 1:
            raise ValueError('Expected one [1,512] endpoint pair and positive counts')
        batches = []
        for offset in range(0, candidates, chunk):
            n = min(chunk, candidates-offset)
            path, _, left, right = self.bridge.paired(
                start.expand(n,-1), goal.expand(n,-1), temperature, rng)
            actions = self.decode(path)[0].long()
            batches.append((path, actions, left, right))
        paths, commands, left, right = map(torch.cat, zip(*batches))
        mse = (left-right).square().mean(-1)
        if not torch.isfinite(mse).all():
            raise FloatingPointError('Invalid midpoint score')
        best = mse.argmin()
        return dict(paths=paths, commands=commands, left=left, right=right,
                    meet_mse=mse, index=best, selected=commands[best])
