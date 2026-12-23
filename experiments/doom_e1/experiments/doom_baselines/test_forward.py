"""CPU-only synthetic checks for the two forward-model planners."""

import unittest

import torch
from torch.nn import functional as F

from .common import Batch, Config, Inputs, quantize
from .lewm import ActSWM, LeWM


class ForwardTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.cfg = Config(dim=32, horizon=10)
        self.frames = torch.rand(2, 4, 3, 32, 32)
        self.past = quantize(torch.rand(2, 4, 36))
        self.goal = torch.rand(2, 3, 32, 32)
        self.inputs = Inputs(self.frames, self.past, self.goal)
        self.commands = quantize(torch.rand(2, 5, 36))
        # A five-decision branch must also work with a ten-decision model.
        future = torch.cat((torch.rand(2, 4, 3, 32, 32), self.goal[:, None]), 1)
        self.batch = Batch(self.inputs, future, self.commands)

    def test_teacher_forcing_alignment(self):
        model = LeWM(self.cfg)
        # Exercise action conditioning without an optimizer step. The default
        # LeWM modulation starts at zero, giving identical untrained scores.
        torch.nn.init.normal_(model.blocks[0].modulation.weight, std=0.1)
        observed = model.encoder(torch.cat((self.frames, self.batch.future), dim=1))
        commands = torch.cat((self.past, self.commands), dim=1)
        predicted = torch.stack([
            model._step(observed[:, t:t + 4], commands[:, t:t + 5]) for t in range(5)
        ], 1)
        losses = model.loss(self.batch)
        torch.testing.assert_close(losses["prediction"], F.mse_loss(predicted, observed[:, 4:]))
        torch.testing.assert_close(losses["loss"], losses["prediction"] + 0.1 * losses["sigreg"])

    def test_frozen_readout_has_input_gradients(self):
        model = ActSWM(self.cfg)
        self.batch.future.requires_grad_()
        losses = model.loss(self.batch)
        self.assertTrue(all(not p.requires_grad for p in model.idm.parameters()))
        expected = (losses["prediction"] + 0.5 * losses["hinge"] + losses["idm_observed"]
                    + losses["idm_predicted"] + 0.09 * losses["sigreg"])
        torch.testing.assert_close(losses["loss"], expected)
        (image_grad,) = torch.autograd.grad(losses["idm_observed"], self.batch.future)
        (action_grad,) = torch.autograd.grad(losses["idm_predicted"], model.blocks[0].modulation.weight)
        self.assertGreater(image_grad.abs().sum().item(), 0)
        self.assertGreater(action_grad.abs().sum().item(), 0)

    @torch.no_grad()
    def test_rollout_causal_and_goal_independent(self):
        model = ActSWM(self.cfg).eval()
        torch.nn.init.normal_(model.blocks[0].modulation.weight, std=0.1)
        actions = self.commands[:, None].repeat(1, 2, 1, 1)
        actions[:, 1, -1] = 0
        predicted = model.rollout(self.inputs, actions)
        torch.testing.assert_close(predicted[:, 0, :-1], predicted[:, 1, :-1])
        self.assertFalse(torch.allclose(predicted[:, 0, -1], predicted[:, 1, -1]))
        other = Inputs(self.frames, self.past, 1 - self.goal)
        torch.testing.assert_close(model.rollout(other, actions), predicted)

    @torch.no_grad()
    def test_mixed_cem_budget_reproducibility_and_legal_scoring(self):
        model = LeWM(self.cfg).eval()
        torch.nn.init.normal_(model.blocks[0].modulation.weight, std=0.1)
        for k in (1, 17):
            with self.subTest(candidates=k):
                plan = model.plan(self.inputs, k, torch.Generator().manual_seed(41))
                repeat = model.plan(self.inputs, k, torch.Generator().manual_seed(41))
                self.assertEqual(plan.actions.shape, (2, k, 10, 36))
                torch.testing.assert_close(plan.actions, repeat.actions)
                torch.testing.assert_close(plan.actions, quantize(plan.actions))
                torch.testing.assert_close(plan.costs, model.score(self.inputs, plan.actions))
        with self.assertRaises(ValueError):
            model.plan(self.inputs, 0, torch.Generator())
