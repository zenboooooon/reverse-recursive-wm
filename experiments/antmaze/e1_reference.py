"""Selected E1 variant C. Only the optional verification command reads weights."""
import hashlib
import json
from pathlib import Path

import torch

from axes_c4 import Model
from axes_gru_joint import replace_dynamics, real_loss
from axes_reverse_wm import ReverseWM

REF = json.loads(Path(__file__).with_name('e1.json').read_text())


def build():
    enc = Model('C4', REF['vocab'])
    enc.time_ranking = enc.branch_encoder = True
    wm = ReverseWM(enc, 'C', (1., 1., 0.))
    wm.bridge.reverse.direct_prediction = True
    wm.joint = True
    replace_dynamics(enc, no_dyn_history=True)
    enc.requires_grad_(True)
    enc.time.requires_grad_(False)
    return wm


def joint_loss(wm, frames, actions, forks):
    enc = wm.encoder
    with torch.autocast('cuda', torch.bfloat16, enabled=frames.is_cuda):
        z, g = enc.encode(frames, actions)
        aux, _ = enc.latent_objective(z, g, actions)
    loss, _ = wm.objective(z, actions)
    return loss + (aux + real_loss(enc, z, actions, forks)[0])


def load(path):
    with open(path, 'rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != REF['sha256']:
            raise ValueError('Expected the 2026-12-18 11:12 JST checkpoint')
    ck = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
    if ck['step'] != REF['step'] or ck['config'] != REF['config']:
        raise ValueError('Unexpected configuration')
    wm = build()
    wm.encoder.load_state_dict(ck['encoder'], strict=True)
    wm.bridge.load_state_dict(ck['bridge'], strict=True)
    return wm.eval().requires_grad_(False)


if __name__ == '__main__':
    import sys
    wm = load(sys.argv[1])
    with torch.inference_mode():
        visual = wm.encoder.visual(torch.zeros(4, 5, 192, 192)).unsqueeze(0)
        z, goal = wm.encoder.fuse(visual, torch.ones(1, 4, 16))
        torch.testing.assert_close(z[:, 256:], goal[:, 256:])
        path, actions = wm.sample(z, goal)
        assert actions.shape == (1, 10, 4, 4) and torch.isfinite(path).all()
        print('Verified E1 checkpoint and 10-command rollout')
