"""Replay C4 selector comparisons on the fixed test + extra sites."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from axes_reverse_wm import ReverseWM, load_encoder
from axes_shared_wm import SharedWM
from axes_variants import ForwardWM
from axes_selection import select
from e1_fixed10_sensors import sample_window
from uvmax_lower_eval import native_to_wire
@torch.inference_mode()
def propose(model, frames, actions, n, temp, seed, image_only=False):
    device = next(model.parameters()).device
    # Encode only the two four-step windows. No intermediate observations or labels.
    f = torch.as_tensor(np.stack((frames[:4],frames[-4:])),device=device)
    image_only = image_only or not model.goal_history
    goal_actions = np.zeros_like(actions[:4]) if image_only else actions[-4:]
    a = torch.as_tensor(np.stack((actions[:4],goal_actions)),device=device)
    from axes_c4 import normalize
    e = model.encoder
    features = e.visual(f.flatten(0,1)).unflatten(0,(2,4))
    z, g = e.fuse(features, normalize(a))
    if image_only:
        z = torch.cat((z[:1],g[1:]))
    rng = torch.Generator(device=device).manual_seed(seed)
    w=None
    if getattr(model,'uv_select',False):
        from axes_uv_select import weights
        w=weights(f,a)
    commands, scores, picks = select(model,z[:1],z[1:],n,temp,rng,uv_weights=w)
    if hasattr(e,'long_gru') and not getattr(e,'gru_only',False):
        from axes_selection import rank
        pred=e.long_gru(z[:1,256:].expand(n,-1),normalize(commands))[1][:,1]
        scores['gru']=(pred-z[1:,256:]).square().mean(1)
        scores['gru_dyn']=rank(scores['gru'])+rank(scores['dynamics'])
        for k in ('gru','gru_dyn'):
            picks[k]=int(scores[k].argmin())
    raw = commands.int().cpu().numpy().reshape(-1,4)
    wire = native_to_wire(raw[:,:3],raw[:,3]).hex()
    assert len(wire)==320*n
    return [wire[i:i+320] for i in range(0,len(wire),320)], picks, scores
