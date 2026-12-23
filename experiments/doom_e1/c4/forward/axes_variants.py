"""Two isolated changes to the archived C4 system. No extra parameters."""
import torch
from axes_reverse_wm import Bridge, ReverseWM


class ForwardBridge(Bridge):
    def forward(self, start, goal, temperature=1., rng=None):
        # Direct prediction does not use the interpolation fractions. The last
        # context token is the initial query. Swap the two boundary roles so
        # that it is the start, then undo the reverse bridge's output reversal.
        if not self.reverse.direct_prediction:
            raise ValueError("Forward control requires direct prediction")
        path, bases = super().forward(goal, start, temperature, rng)
        return path.flip(1), bases.flip(1)


class ForwardWM(ReverseWM):
    bridge_type = ForwardBridge


def training_states(encoder, frames, actions, goal_history):
    z, visual = encoder.encode(frames, actions)
    if not goal_history:
        # The ordinary C4 slot loss now also trains the visual terminal slot.
        # Keep labels, start history and intermediate targets unchanged.
        z = torch.cat((z[:, :10], visual[:, 10:]), dim=1)
    return z, visual
