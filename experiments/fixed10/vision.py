from pathlib import Path
import sys
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from model import encoder as ENC

BUTTONS = 8

class VisualActionEncoder(nn.Module):
    def __init__(self, size, width, patch, *, channels=3):
        super().__init__()
        config = ENC.ModelConfig(image_size=size, channels=channels, patch_size=patch, width=width,
                                 spatial_layers=2, temporal_layers=2, history_actions=0)
        self.core = ENC.ContextEncoder(config, ENC.SpatialViT)
        self.action_embedding = nn.Linear(BUTTONS, 16)
        self.action_position = nn.Parameter(torch.empty(1, 4, 16))
        nn.init.normal_(self.action_position, std=.02)
        self.cross = nn.MultiheadAttention(width, config.heads, kdim=16, vdim=16, batch_first=True)

    def visual(self, images):
        return self.core.spatial(images.float().div(255))

    def fuse(self, visual, buttons, valid):
        # Each visual query attends only to available incoming actions through that frame.
        # Allow a finite dummy attention output on completely masked rows, then zero it.
        tokens = visual + self.core.position
        blocked = self.core.causal_mask | ~valid[:, None, :].bool()
        available = ~blocked.all(-1)
        blocked[:, :, 0] &= available
        values = self.action_embedding(buttons.float().masked_fill(~valid[..., None].bool(), 0))
        delta = self.cross(tokens, values + self.action_position, values, need_weights=False,
                           attn_mask=blocked.repeat_interleave(self.core.config.heads, 0))[0]
        tokens = tokens + delta.masked_fill(~available[..., None], 0)
        output = self.core.temporal(tokens, mask=self.core.causal_mask)
        return self.core.output_norm(output[:, -1])

    def forward(self, images, buttons, valid):
        features = self.visual(images.flatten(0, 1)).unflatten(0, images.shape[:2])
        return self.fuse(features, buttons, valid)
