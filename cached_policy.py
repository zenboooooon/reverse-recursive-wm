"""Reuse independent spatial features within a race; preserve the temporal encoder and action head."""
from collections import deque
import torch

from train import action_values, policy_features, read_rgbd


class CachedRacePolicy:
    @torch.inference_mode()
    def __init__(self, policy, rgb, depth):
        self.policy = policy
        self.encoder = policy.model.encoder
        self.image_size = self.encoder.config.image_size
        self.history = deque(maxlen=4)
        self.steps = torch.arange(4, device=policy.device)
        self.reference = torch.cat([
            self.encoder.spatial(read_rgbd(rgb[t:t+16],depth[t:t+16],self.image_size).to(policy.device))
            for t in range(0,len(rgb),16)
        ])

    @torch.inference_mode()
    def act(self, rgb, depth, goal):
        frame = read_rgbd(rgb[None],depth[None],self.image_size).to(self.policy.device)
        self.history.append(self.encoder.spatial(frame)[0])
        n = len(self.history)
        current = torch.stack([self.history[0]]*(4-n)+list(self.history))
        windows, masks = [current], [self.steps >= 4-n]
        if self.policy.stage != "current_bc":
            positions = self.steps + goal - 3
            windows.append(self.reference[positions.clamp_min(0)])
            masks.append(positions >= 0)
        z = self.encoder.from_spatial(torch.stack(windows),torch.stack(masks))
        inputs = policy_features(self.policy.model,z[:1],z[1:],self.policy.stage)
        return action_values(self.policy.inverse(inputs))[0].cpu().numpy()
