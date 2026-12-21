"""E1 C4 inference. Run from experiments/doom_c4 in the complete checkout."""
from pathlib import Path

import torch
from torch import nn

from axes_c4 import Model, normalize
from axes_gru_joint import replace_dynamics
from axes_reverse_wm import ReverseWM
from axes_temporal_rank import temporal_rank
from axes_tgru import TimeGRU


def load(tag='human', device='cpu'):
    if tag not in ('branch', 'human'):
        raise ValueError(tag)
    state = torch.load(Path(__file__).with_name(tag+'.pt'), map_location='cpu', weights_only=True)
    encoder = Model('C4', [state['encoder'][f'v{i}'].tolist() for i in range(4)])
    encoder.time_ranking = True
    replace_dynamics(encoder)
    model = ReverseWM(encoder, 'C', (1., 1., 0.))
    model.bridge.reverse.direct_prediction = True
    model.local_head = nn.Sequential(nn.Linear(528, 256), nn.GELU(), nn.Linear(256, 128),
                                     nn.GELU(), nn.Linear(128, 1))
    model.tgru = TimeGRU()
    model.human_only = tag == 'human'
    for name in ('encoder', 'bridge', 'local_head', 'tgru'):
        getattr(model, name).load_state_dict(state[name], strict=True)
    return model.eval().to(device)


def rank(scores):
    ordered = scores.sort().values
    return (torch.searchsorted(ordered, scores) +
            torch.searchsorted(ordered, scores, right=True) - 1) * .5


@torch.inference_mode()
def plan(model, frames, actions, seed=17, count=4096):
    """Return the chosen native commands and the zero-based candidate index."""
    if frames.shape != (2,4,5,192,192) or actions.shape != (2,4,4,4):
        raise ValueError('Expected two four-frame and four-command histories')
    if count < 32:
        raise ValueError('Use at least 32 candidates')
    enc = model.encoder
    features = enc.visual(frames.flatten(0,1)).unflatten(0,(2,4))
    z = enc.fuse(features, normalize(actions))[0]
    rng = torch.Generator(device=z.device).manual_seed(seed)
    batches = []
    for i in range(0, count, 256):
        n = min(count-i, 256)
        start = z[:1].expand(n,-1)
        path, commands = model.sample(start, z[1:].expand(n,-1), 20., rng)
        time = temporal_rank(path, goal_only=True)[0]
        a = normalize(commands)
        pred = model.tgru(start.contiguous(), a)
        mid = (pred[:,:9]-path[:,1:10,:128]).square().mean(2).mean(1)
        d = path[...,160:]
        local = -model.local_head(torch.cat((d[:,:-1], a, d[:,1:]), -1)).squeeze(-1).mean(1)
        batches.append((commands, time, mid, local))
    commands, time, mid, local = (torch.cat(v) for v in zip(*batches))
    score = rank(time) + rank(mid)
    if not model.human_only:
        score += rank(local)
    top = torch.argsort(score, stable=True)[:4 if model.human_only else 32]
    index = top[mid[top].argmin()]
    return commands[index], int(index)


if __name__ == '__main__':
    import sys
    device = sys.argv[1] if len(sys.argv)>1 else 'cpu'
    for tag in ('human', 'branch'):
        model = load(tag, device)
        frames = torch.zeros(2,4,5,192,192,device=device)
        actions = torch.zeros(2,4,4,4,device=device,dtype=torch.long)
        out, index = plan(model, frames, actions, count=32)
        assert out.shape == (10,4,4) and 0 <= index < 32
        print(tag, 'OK')
