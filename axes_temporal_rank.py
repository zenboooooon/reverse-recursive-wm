"""Time order on RMS distances in the 128-dimensional time subspace."""

from functools import lru_cache
from itertools import combinations

import torch
from torch.nn import functional as F

SCALE = 0.1


@lru_cache(None)
@torch.inference_mode(False)
def triples(n, device, goal_only):
    # Use both directions within a trajectory. Never compare across trajectories.
    rows = [(a, b, c) for a, b, c in combinations(range(n), 3)]
    if goal_only:
        rows = [(c, b, a) for a, b, c in rows if c == n - 1 and a > 0]
    else:
        rows += [(c, b, a) for a, b, c in rows]
    return torch.tensor(rows, device=device).T.contiguous()


def temporal_rank(z, goal_only=False, width=128):
    # Each ordered triple contributes log(1+exp((near-far)/scale)).
    t = z[..., :width].float()
    a, b, c = triples(t.size(1), t.device, goal_only)
    if goal_only:
        dist = (t - t[:, -1:]).norm(dim=-1) / (width**0.5)
        gap = dist[:, c] - dist[:, b]
    else:
        dist = (t[:, :, None] - t[:, None, :]).norm(dim=-1) / (width**0.5)
        gap = dist[:, a, c] - dist[:, a, b]
    loss = F.softplus(-gap / SCALE).mean(-1)
    acc = ((gap > 0).float() + 0.5 * (gap == 0).float()).mean(-1)
    return loss, acc
