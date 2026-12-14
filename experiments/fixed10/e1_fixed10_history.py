"""Generate ten action-bearing state latents and decode each state's incoming command history."""
import math
from functools import partial

import torch
from torch.nn import functional as F

from e1_fixed10 import DiffusionHumanWM, HumanWM, movement_repulsion_shift, normalize
from core import mlp
from latent_diffusion import LatentDiffusionWM


class IncomingActions:
    """Decode the four incoming four-tic decisions of a single latent."""

    @staticmethod
    def history_targets(a):
        """At stage j the four oldest-to-newest incoming blocks are a[j:j+4]."""
        return a.unfold(1, 4, 1).movedim(-1, 2)

    def history_fields(self, states):
        logits = self.history_readout(states).float()
        return logits.reshape(*states.shape[:-1], 4, 4, sum(self.sizes)).split(self.sizes, dim=-1)

    def history_ce(self, fields, targets):
        errors = []
        for i, logits in enumerate(fields):
            vocab = getattr(self, f"values{i}")
            values = targets[..., i].contiguous()
            indices = torch.searchsorted(vocab, values).clamp_max(len(vocab) - 1)
            known = vocab[indices] == values
            labels = indices.masked_fill(~known, -100)
            error = F.cross_entropy(logits.flatten(0, -2), labels.flatten(), reduction="sum")
            errors.append(error / known.sum().clamp_min(1))
        return torch.stack(errors).mean()

    @staticmethod
    def overlap_js(fields):
        """JS averaged over fields, adjacent states, shared history slots and tics."""
        distances = []
        for field in fields:
            p = F.log_softmax(field[:, :-1, 1:].float(), dim=-1)
            q = F.log_softmax(field[:, 1:, :-1].float(), dim=-1)
            mixture = torch.logaddexp(p, q) - math.log(2)
            js = (p.exp() * (p - mixture) + q.exp() * (q - mixture)).sum(dim=-1) / 2
            distances.append(js.mean())
        return torch.stack(distances).mean()


class OverlapTransformerWM(IncomingActions, HumanWM):
    """Retain the pairwise IDM for execution and supervise single-latent histories."""

    def __init__(self, vocab, *, sensors=False):
        super().__init__(vocab, sensors=sensors)
        self.history_readout = mlp(512, 384, 4 * 4 * sum(self.sizes))

    def auxiliary_losses(self, states, path, actions):
        targets = self.history_targets(actions)
        real = self.history_fields(states)
        generated = self.history_fields(path[:, 1:-1])
        # z0 and the training-only z10 provide action-bearing boundary labels.
        # The bridge itself always generates z9..z1 from the image-only goal.
        chain = [torch.cat((r[:, :1], g, r[:, -1:]), dim=1)
                 for r, g in zip(real, generated, strict=True)]
        return dict(history_real_ce=self.history_ce(real, targets),
                    history_generated_ce=self.history_ce(generated, targets[:, 1:-1]),
                    overlap_js=self.overlap_js(chain))


class StartReconstructionWM(OverlapTransformerWM):
    """Take a tenth reverse step using only the nine generated states."""

    def __init__(self, vocab, *, sensors=False):
        super().__init__(vocab, sensors=sensors)
        self.last_position = torch.nn.Parameter(torch.zeros_like(self.reverse.position[:1]))

    def predict_start(self, interior):
        if interior.ndim != 3 or interior.size(1) != 9:
            raise ValueError("Expected nine interior states in chronological order")
        history = interior.flip(1)
        positions = torch.cat((self.reverse.position[2:], self.last_position)).to(history.dtype)
        return history[:, -1] + self.reverse.correction_from_tokens(history + positions)

    def start_reconstruction_error(self, interior, current):
        return (self.predict_start(interior).float() - current.detach().float()).square().mean(-1)

    def training_bridge(self, current, goal, true, h):
        path, losses = super().training_bridge(current, goal, true, h)
        losses["start_reconstruction_mse"] = self.start_reconstruction_error(path[:, 1:-1], current).mean()
        return path, losses


class HistoryDiffusionWM(IncomingActions, DiffusionHumanWM):
    """The image-only goal conditions a separate, action-bearing terminal state."""

    def __init__(self, vocab, *, sensors=False):
        super().__init__(vocab, sensors=sensors)
        del self.idm
        self.diffusion = LatentDiffusionWM(512, 256, range(100, 0, -10), 8, joint=True)
        self.history_readout = mlp(512, 384, 4 * 4 * sum(self.sizes))

    def fields(self, path):
        # One newly completed four-tic block for each generated z_1 through z_10.
        return tuple(field[:, :, -1] for field in self.history_fields(path[:, 1:]))

    @torch.inference_mode(False)
    @torch.enable_grad()
    def movement_repulsion(self, states, *, strength, temperature):
        """Repel stochastic candidates by their movement distributions at decisions 1–9.

        states is the predicted clean trajectory in the model's far-to-near order.
        Row zero is the deterministic baseline and index zero is the action-bearing
        terminal state. Neither participates in the pairwise potential.
        """
        shift = torch.zeros_like(states)
        if len(states) < 3:
            return shift
        interior = states[1:, 1:].detach().clone().requires_grad_()
        # Only the newest history slot is used to generate commands. Skip the
        # other three slots' large output projections during the guidance pass.
        layer = self.history_readout[-1]
        width = 4 * sum(self.sizes)
        hidden = self.history_readout[1](self.history_readout[0](interior))
        newest = F.linear(hidden, layer.weight[-width:], layer.bias[-width:]).float()
        fields = newest.unflatten(-1, (4, sum(self.sizes))).split(self.sizes, dim=-1)
        shift[1:, 1:] = movement_repulsion_shift(interior, fields, temperature, strength)
        return shift

    def diffusion_path(self, current, goal, noise, *, repel_clean=None):
        # The 100% residual targets z_10; its base is the observable goal g.
        far_to_near = self.diffusion.unroll(current, goal, initial_noise=noise, repel_clean=repel_clean)
        return torch.cat((current[:, None], far_to_near.flip(1)), dim=1)

    def training_bridge(self, current, goal, true, h):
        if h != 10:
            raise ValueError("History diffusion requires ten decisions")
        targets = true[:, 1:].detach().flip(1)
        generator = None if self.training else torch.Generator(device=current.device).manual_seed(18)
        velocity = self.diffusion.denoising_loss(current, goal, targets, generator=generator)
        noise = torch.randn_like(targets) if self.training else torch.zeros_like(targets)
        return self.diffusion_path(current, goal, noise), dict(diffusion_velocity_mse=velocity)

    def sample_bridge(self, s, goal, generator, temperature, h, *, repulsion_strength=0.):
        if h != 10:
            raise ValueError("History diffusion requires ten decisions")
        noise = torch.randn((len(s), 10, 512), device=s.device, generator=generator) * temperature**0.5
        noise[0].zero_()
        repel_clean = (partial(self.movement_repulsion, strength=repulsion_strength, temperature=temperature)
                       if repulsion_strength else None)
        return self.diffusion_path(s, goal, noise, repel_clean=repel_clean)

    def objective(self, rgb, a, h=10):
        z, goal = self.encode(rgb, a)
        true = z.detach()
        path, bridge_loss = self.training_bridge(z[:, 0], goal, true, h)
        targets = self.history_targets(a)
        real_ce = self.history_ce(self.history_fields(z), targets)
        generated_fields = self.history_fields(path)
        generated_ce = self.history_ce(tuple(x[:, 1:] for x in generated_fields), targets[:, 1:])
        actions = normalize(a[:, -h:])
        rollout = self.rollout(z[:, 0], actions)
        end = self.visual(rollout[:, -1]).float()
        similarity = F.normalize(end) @ F.normalize(goal).T / 0.1
        metrics = dict(
            history_real_ce=real_ce,
            history_generated_ce=generated_ce,
            overlap_js=self.overlap_js(generated_fields),
            reverse_mse=F.mse_loss(path[:, 1:], true[:, 1:]),
            forward_one=F.mse_loss(self.advance(z[:, :-1], actions).float(), true[:, 1:]),
            forward_roll=F.mse_loss(rollout.float(), true[:, 1:]),
            goal_mse=F.mse_loss(end, goal.detach()),
            contrast=F.cross_entropy(similarity, torch.arange(len(z), device=z.device)),
            **bridge_loss,
        )
        total = sum(value * (0.5 if name in ("history_real_ce", "history_generated_ce") else 1.)
                    for name, value in metrics.items())
        return total, metrics
