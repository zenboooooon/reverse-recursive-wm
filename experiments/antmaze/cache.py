"""Encode one isolated trajectory with an already frozen lower adapter."""
from pathlib import Path
import numpy as np
from protocol import history, goal_input


def encode_episode(lower, frames, actions, path, dim, batch=64):
    path = Path(path)
    if len(frames) != 1001 or len(actions) not in (1000,1001):
        raise ValueError('Pass one complete AntMaze episode')
    states, goals = [], []
    for start in range(0,len(frames),batch):
        end = min(start+batch,len(frames))
        samples = [history(frames,actions,t) for t in range(start,end)]
        states.append(lower.encode(*(np.concatenate(v) for v in zip(*samples))))
        goals.append(lower.encode(*goal_input(frames[start:end])))
    arrays = dict(states=np.concatenate(states).astype(np.float16),
                  goals=np.concatenate(goals).astype(np.float16))
    for v in arrays.values():
        if v.shape != (1001,dim) or not np.isfinite(v).all():
            raise ValueError('Invalid latent data')
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('xb') as f:
        np.savez(f,**arrays)
