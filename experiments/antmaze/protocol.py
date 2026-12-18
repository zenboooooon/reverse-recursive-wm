"""Provisional AntMaze experiment contract. No training entry point."""
from itertools import product
from typing import Protocol
import numpy as np

LOCAL = 10
STAGES = 9
ARMS = tuple(product(('fixed', 'random'), (10, 5)))


class Lower(Protocol):
    # Input: RGB uint8 [B,4,64,64,3], incoming float32 [B,4,8],
    # valid frame and incoming-action masks bool [B,4]. Output: float32 [B,D].
    def encode(self, frames, incoming, valid, has_action): ...
    # Return selected float32 [B,10,8] using only the given latents and frozen WM.
    def select(self, current, goal, candidates, seed): ...


def goal_input(images):
    assert images.ndim == 4 and images.shape[1:] == (64, 64, 3)
    b = len(images)
    return (np.repeat(images[:, None], 4, axis=1), np.zeros((b, 4, 8), np.float32),
            np.ones((b, 4), bool), np.zeros((b, 4), bool))


def history(frames, actions, t):
    # Arrays must contain only one episode. a[i] takes o[i] to o[i+1].
    assert 0 <= t < len(frames) and len(actions) >= t
    idx = np.arange(t-3, t+1)
    a = np.zeros((4, 8), np.float32)
    if t:
        a[idx > 0] = np.asarray(actions[max(0,t-4):t])
    return (np.asarray([frames[max(0,i)] for i in idx])[None], a[None],
            (idx >= 0)[None], (idx > 0)[None])


def targets(t, end, mode, rng, low=20, high=200):
    """Use per-episode observation indices. Both arms share eligible starts."""
    if not (0 <= t <= end-low and LOCAL < low <= high and mode in ('fixed','random')):
        raise ValueError('Invalid start, mode or horizon range')
    h = end-t if mode == 'fixed' else int(rng.integers(low, min(high, end-t)+1))
    # Nearest observation to each of nine equally spaced targets, exact final +10.
    return h, t + h - (np.arange(1, STAGES+1)*(h-LOCAL) + STAGES//2)//STAGES


def time_inputs(h):
    if h <= LOCAL:
        raise ValueError('Remote horizon must exceed the local horizon')
    offsets = np.linspace(h, LOCAL, STAGES+1)
    return np.stack((np.full(STAGES, h/1000), offsets[1:]/offsets[:-1]), axis=1).astype(np.float32)


def check_lower(lower, dim):
    x = np.zeros((1,64,64,3), np.uint8)
    s = lower.encode(*history(x, [], 0))
    g = lower.encode(*goal_input(x))
    for z in (s,g):
        assert z.shape == (1,dim) and z.dtype == np.float32 and np.isfinite(z).all()
    a = lower.select(s,g,4,17)
    assert a.shape == (1,LOCAL,8) and a.dtype == np.float32
    assert np.isfinite(a).all() and np.abs(a).max() <= 1


def episode(env, lower, upper, task, seed, execute, candidates=256, horizon=100):
    """upper(states, current, goal, horizon) receives only observations up to the current action."""
    if execute not in (5,10):
        raise ValueError('Unknown update interval')
    np.random.seed(seed)
    env.action_space.seed(seed)
    obs, info = env.reset(seed=seed, options={'task_id':task})
    goal = lower.encode(*goal_input(info['goal'][None]))
    frames, actions, states = [obs.copy()], [], []
    plans = 0
    while True:
        t = len(actions)
        for j in range(len(states), t+1):
            states.append(lower.encode(*history(frames, actions, j)))
        current = lower.encode(*goal_input(frames[-1][None]))
        local = upper(np.stack(states, axis=1), current, goal, horizon)
        assert local.shape == goal.shape and np.isfinite(local).all()
        key = int(np.random.SeedSequence([seed,t]).generate_state(1)[0])
        block = lower.select(states[-1], local, candidates, key)
        assert block.shape == (1,10,8) and np.isfinite(block).all()
        plans += 1
        for command in block[0,:execute]:
            action = np.clip(command, env.action_space.low, env.action_space.high).astype(np.float32)
            obs, _, done, timeout, info = env.step(action)
            actions.append(action.copy())
            frames.append(obs.copy())
            if done or timeout:
                return dict(success=float(info['success']), steps=len(actions), plans=plans,
                            candidates=plans*candidates, task=task, seed=seed, execute=execute)
