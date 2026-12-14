import math
import os
import torch
from torch import nn
from reverse_transformer import ReverseTransformerWM

WIDTH, STEPS, CODE = 512, 10, 16
BUTTONS = ("MOVE_FORWARD","MOVE_BACKWARD","MOVE_LEFT","MOVE_RIGHT","TURN_LEFT","TURN_RIGHT","ATTACK","USE")

def logits_to_buttons(logits, buttons):
    """Apply the thresholds and opposing-button tie break used by Policy.act."""
    values = logits > 0
    for left, right in (("TURN_LEFT", "TURN_RIGHT"), ("MOVE_LEFT", "MOVE_RIGHT"),
                        ("MOVE_FORWARD", "MOVE_BACKWARD")):
        if left in buttons and right in buttons:
            i, j = buttons.index(left), buttons.index(right)
            conflict = values[..., i] & values[..., j]
            prefer_left = logits[..., i] > logits[..., j]
            values[..., i] &= ~(conflict & ~prefer_left)
            values[..., j] &= ~(conflict & prefer_left)
    return values.to(torch.uint8)

def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))


class Fixed10Policy(nn.Module):
    def __init__(self):
        super().__init__()
        # Each recursive stage is supervised at precisely +9, +8, ..., +1 decisions.
        self.reverse = ReverseTransformerWM(WIDTH, range(90, 0, -10), full_history=True)
        # A single path code is shared across all nine stages, as in planning20.
        self.prior = mlp(2 * WIDTH, 256, 2 * CODE)
        self.posterior = mlp((STEPS + 1) * WIDTH, 256, 2 * CODE)
        self.offsets = nn.ModuleList(nn.Linear(CODE, WIDTH, bias=False) for _ in range(STEPS - 1))
        nn.init.zeros_(self.prior[-1].weight)
        nn.init.zeros_(self.prior[-1].bias)
        for offset in self.offsets:
            nn.init.normal_(offset.weight, std=0.01 / math.sqrt(CODE))
        self.idm = mlp(3 * WIDTH, 384, len(BUTTONS))
        self.action_embedding = nn.Linear(len(BUTTONS), 64)
        self.forward_delta = mlp(WIDTH + 64, 384, WIDTH)
        # Map action-bearing dynamics states into the goal encoder's action-masked space.
        self.visual_delta = mlp(WIDTH, 256, WIDTH)

    @staticmethod
    def gaussian(params):
        mean, logvar = params.float().chunk(2, dim=-1)
        return mean, logvar.clamp(-8, 4)

    def reverse_path(self, current, goal, code):
        history = [goal]
        for offset in self.offsets:
            history.append(self.reverse.predict_stage(current, history) + offset(code))
        return torch.stack([current, *reversed(history)], dim=1)

    def action_logits(self, path):
        before, after = path[:, :-1], path[:, 1:]
        return self.idm(torch.cat((before, after, after - before), dim=-1)).float()

    def advance(self, state, actions):
        buttons = self.action_embedding(actions.float())
        return state + self.forward_delta(torch.cat((state, buttons), dim=-1))

    def rollout(self, current, actions):
        states = []
        for command in actions.unbind(dim=1):
            current = self.advance(current, command)
            states.append(current)
        return torch.stack(states, dim=1)

    def visual(self, state):
        return state + self.visual_delta(state)

    @torch.inference_mode()
    def candidates(self, current, goal, count=16, temperature=1., generator=None):
        """Candidate 0 is the prior mean with thresholded buttons. Lower cost is better."""
        if count < 1 or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Expected positive count and nonnegative finite temperature")
        if current.ndim != 2 or current.shape != goal.shape or current.shape[-1] != WIDTH:
            raise ValueError("Expected current and goal [batch,512]")
        current, goal = current.float(), goal.float()
        batch = len(current)
        mean, logvar = self.gaussian(self.prior(torch.cat((current, goal), dim=-1)))
        code = mean[:, None].expand(-1, count, -1).clone()
        if count > 1 and temperature > 0:
            noise = torch.randn((batch, count - 1, CODE), device=code.device, generator=generator)
            code[:, 1:] += math.sqrt(temperature) * (0.5 * logvar[:, None]).exp() * noise
        starts = current.repeat_interleave(count, dim=0)
        goals = goal.repeat_interleave(count, dim=0)
        paths = self.reverse_path(starts, goals, code.flatten(0, 1))
        logits = self.action_logits(paths).unflatten(0, (batch, count))
        if count > 1 and temperature > 0:
            # Logistic noise makes thresholding equivalent to Bernoulli(sigmoid(logit / T)).
            u = torch.rand(logits[:, 1:].shape, device=logits.device, generator=generator)
            logits[:, 1:] += temperature * torch.logit(u, eps=1e-6)
        commands = logits_to_buttons(logits, BUTTONS)
        endpoint = self.rollout(starts, commands.flatten(0, 1))[:, -1]
        costs = (self.visual(endpoint).float() - goals).square().mean(-1)
        return commands, costs.reshape(batch, count)


def save(path, state):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)
