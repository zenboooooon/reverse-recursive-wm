"""Synthetic CPU checks for the InJepa loop, losses and score conventions."""
import unittest

import torch
from torch.nn import functional as F

from .common import Batch, Config, Inputs, encode_actions, quantize
from .injepa import InJepa, _relative_error


class InJepaTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.model = InJepa(Config(dim=32, channels=5))
        self.inputs = Inputs(torch.rand(2, 4, 5, 32, 32), quantize(torch.rand(2, 4, 36)),
                             torch.rand(2, 5, 32, 32))

    def test_branch_loss_and_departure_alignment(self):
        future = torch.cat((torch.rand(2, 4, 5, 32, 32), self.inputs.goal[:, None]), 1)
        actions = quantize(torch.randn(2, 5, 36))
        # Short branches also train the same one-step modules as the main trajectory.
        loss = self.model.loss(Batch(self.inputs, future, actions))
        self.assertTrue(all(x.ndim == 0 and x.isfinite() for x in loss.values()))
        with torch.no_grad():
            observed = self.model.encoder(torch.cat((self.inputs.frames, future), 1))
            embedded = self.model.action(torch.cat((self.inputs.past, actions), 1))
            pred = torch.stack([self.model.f(observed[:, t:t+4], embedded[:, t+1:t+5])
                                for t in range(5)], 1)
            torch.testing.assert_close(loss["prediction"], F.mse_loss(pred, observed[:, 4:]))
        # The prior and posterior receive latent supervision only. Historical
        # actions enter Q with stopped gradients at the shared embedding.
        grad = torch.autograd.grad(loss["qg"], self.model.q.out[-1].weight,
                                   allow_unused=True, retain_graph=True)[0]
        self.assertIsNone(grad)
        grad = torch.autograd.grad(loss["reconstruction"], self.model.action[0].weight,
                                   allow_unused=True, retain_graph=True)[0]
        self.assertIsNone(grad)
        loss["loss"].backward()
        for name, p in self.model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(p.grad.isfinite().all(), name)

    @torch.no_grad()
    def test_coupled_rollout_and_scores(self):
        model = self.model.eval()
        recorded = []
        with model.q.register_forward_hook(lambda _, args, out: recorded.append((*args, out))):
            plan = model.plan(self.inputs, 3, torch.Generator().manual_seed(42))
        self.assertEqual(plan.actions.shape, (2, 3, 10, 36))
        torch.testing.assert_close(plan.actions, quantize(plan.actions))
        predicted = model.rollout(self.inputs, plan.actions)
        start = model.encoder(self.inputs.frames[:, -1])
        goal = model.encoder(self.inputs.goal)
        before = torch.cat((start[:, None, None].expand(-1, 3, 1, -1), predicted[:, :, :-1]), 2)
        for t, (state, memory, xi, _) in enumerate(recorded):
            torch.testing.assert_close(state, before[:, :, t].flatten(0, 1))
            torch.testing.assert_close(memory, recorded[0][1])
            torch.testing.assert_close(xi, recorded[0][2])
        intent = torch.stack([item[-1] for item in recorded], 1).reshape_as(predicted)
        residual = (intent - predicted).abs().mean(-1) / (intent - before).abs().mean(-1)
        distance = (predicted[:, :, -1] - goal[:, None]).abs().mean(-1)
        normalized = distance / (start - goal).abs().mean(-1, keepdim=True)
        torch.testing.assert_close(plan.costs, normalized + residual.amax(-1))
        # ACC3/5 scoring is deliberately independent of Q and G.
        torch.testing.assert_close(model.score(self.inputs, plan.actions), distance)
        other = Inputs(self.inputs.frames, self.inputs.past, 1 - self.inputs.goal)
        torch.testing.assert_close(model.rollout(other, plan.actions), predicted)

    @torch.no_grad()
    def test_feedback_controls(self):
        model = self.model.eval()
        outputs, intents = {}, {}
        for mode in ("proposal", "posthoc", "action", "full"):
            model.feedback = mode
            intents[mode] = []
            with model.q.register_forward_hook(lambda _, args, out: intents[mode].append(out)):
                outputs[mode] = model.plan(self.inputs, 1, torch.Generator().manual_seed(41))
        torch.testing.assert_close(outputs["proposal"].actions, outputs["posthoc"].actions)
        for mode in ("posthoc", "action"):
            torch.testing.assert_close(intents["proposal"], intents[mode])
        for output in outputs.values():
            torch.testing.assert_close(output.actions[:, :, 0], outputs["full"].actions[:, :, 0])
        self.assertFalse(torch.allclose(intents["full"][1], intents["action"][1]))
        repeat = model.plan(self.inputs, 1, torch.Generator().manual_seed(41))
        torch.testing.assert_close(repeat.actions, outputs["full"].actions)
        torch.testing.assert_close(repeat.costs, outputs["full"].costs)

    def test_tic_classes_span_the_doom_command_grid(self):
        values = torch.tensor([[[-127, 127, -32768, 63], [127, -127, 32512, 0],
                                [0, 0, 0, 2], [-50, 40, -256, 1]]])
        labels = encode_actions(values)
        head = self.model.g
        motion = []
        for i, (scale, count) in enumerate(zip(head.scales, head.sizes)):
            idx = (labels.unflatten(-1, (4, 9))[..., i] * scale).round().long() + scale
            motion.append(F.one_hot(idx, count) * 30.)
        bits = labels.unflatten(-1, (4, 9))[..., 3:] * 60 - 30
        logits = torch.cat((*motion, bits), -1)
        torch.testing.assert_close(head.decode(logits), labels)
        self.assertLess(head.loss(logits, labels).item(), 1e-6)

    def test_negligible_requests(self):
        prev = torch.zeros(3, 1)
        desired = torch.tensor([[0.], [0.], [1.]])
        after = torch.tensor([[0.], [2e-6], [0.75]])
        torch.testing.assert_close(_relative_error(desired, prev, after), torch.tensor([1., 2., 0.25]))
