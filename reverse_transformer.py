"""Autoregressive reverse WM over the same far-to-near stages as the MLP."""

import torch
from torch import nn


class ReverseTransformerWM(nn.Module):
    def __init__(self, width, schedule, *, full_history=True, heads=4, ff_width=256):
        super().__init__()
        self.schedule = tuple(schedule)
        if not self.schedule:
            raise ValueError("The reverse WM needs at least one prediction stage")
        previous = (100, *self.schedule[:-1])
        if any(not 0 < p < q for p, q in zip(self.schedule, previous)):
            raise ValueError("Stage percentages must decrease from the goal toward the current state")
        self.fractions = tuple(float(p / q) for p, q in zip(self.schedule, previous))
        self.full_history = full_history
        self.direct_prediction = False
        # Token 0 is the current observation, token 1 the goal, then the predicted stages.
        self.position = nn.Parameter(torch.empty(len(self.schedule) + 1, width))
        nn.init.normal_(self.position, std=0.02)
        self.attention_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, ff_width), nn.GELU(), nn.Linear(ff_width, width))

    def predict_stage(self, current, history, fraction=None):
        """Predict one stage from [goal, prediction_0, ...], each shaped [batch, width]."""
        stage = len(history) - 1
        if not 0 <= stage < len(self.schedule):
            raise ValueError("History must start at the goal and end before the requested prediction")
        position = self.position.to(dtype=current.dtype)
        if self.full_history:
            tokens = torch.stack((current, *history), dim=1) + position[: stage + 2]
        else:
            tokens = torch.stack((current + position[0], history[-1] + position[stage + 1]), dim=1)

        prediction = self.correction_from_tokens(tokens)
        if self.direct_prediction:
            return prediction
        if fraction is None:
            fraction = self.fractions[stage]
        return torch.lerp(current, history[-1], fraction) + prediction

    def correction_from_tokens(self, tokens):
        # Only the last token needs an output. Its entire key/value prefix is causal.
        normalized = self.attention_norm(tokens)
        attended, _ = self.attention(normalized[:, -1:], normalized, normalized, need_weights=False)
        attended = attended[:, 0]
        return attended + self.ff(self.ff_norm(tokens[:, -1] + attended))

    def unroll(self, current, goal, fractions=None):
        history = [goal]
        for stage in range(len(self.schedule)):
            fraction = None if fractions is None else fractions[:, stage : stage + 1]
            history.append(self.predict_stage(current, history, fraction))
        return torch.stack(history[1:], dim=1)

    def plan(self, current, goal, max_depth=None, cosine_threshold=None):
        depth = len(self.schedule)
        if max_depth not in (None, depth) or cosine_threshold is not None:
            raise ValueError("This experiment uses all configured recursive stages")
        final = self.unroll(current, goal)[:, -1]
        depths = torch.full((len(current),), depth, dtype=torch.long, device=current.device)
        stopped = torch.zeros_like(depths, dtype=torch.bool)
        return final, depths, stopped
