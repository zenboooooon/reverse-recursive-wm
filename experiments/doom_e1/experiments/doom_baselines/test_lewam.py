"""Synthetic checks for joint LeWAM prediction and planning with frozen weights."""
import unittest

import torch

from .common import Batch, Config, Inputs, quantize
from .lewam import LeWAM


class LeWAMTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.model = LeWAM(Config(dim=32), flow_steps=2, refine_steps=2).eval()
        self.inputs = Inputs(torch.rand(2, 4, 3, 32, 32), quantize(torch.rand(2, 4, 36)),
                             torch.rand(2, 3, 32, 32))

    def test_clean_and_noisy_streams_are_isolated(self):
        # Exercise an active gate even though AdaLN-Zero initializes it to zero.
        for block in self.model.blocks:
            torch.nn.init.normal_(block.modulation.weight, std=0.02)
        history = torch.randn(2, 4, 32)
        clean = torch.randn(2, 4, 9, requires_grad=True)
        noisy = torch.randn(2, 8, 9, requires_grad=True)
        goal = torch.randn(2, 32, requires_grad=True)
        context = dict(noisy=noisy, goal=goal, times=torch.rand(2, 2))
        state, velocity = self.model._predict(history, clean, **context)
        # Omitting either disconnected path at inference leaves the other intact.
        torch.testing.assert_close(state, self.model._predict(history, clean)[0])
        torch.testing.assert_close(velocity, self.model._predict(history, **context)[1])
        dg, dc, dn = torch.autograd.grad(velocity[:, :4].sum(), (goal, clean, noisy), retain_graph=True)
        self.assertGreater(dg.abs().sum().item(), 0)
        self.assertEqual(dc.count_nonzero().item(), 0)
        self.assertEqual(dn[:, 4:].count_nonzero().item(), 0)
        dg, dc = torch.autograd.grad(state.sum(), (goal, clean))
        self.assertEqual(dg.count_nonzero().item(), 0)
        self.assertGreater(dc.abs().sum().item(), 0)

    def test_joint_loss_on_five_step_branch(self):
        batch = Batch(self.inputs, torch.rand(2, 5, 3, 32, 32), quantize(torch.rand(2, 5, 36)))
        parts = self.model.loss(batch)
        expected = parts["dynamics"] + parts["flow"] + 0.04 * parts["sigreg"]
        torch.testing.assert_close(parts["loss"], expected)
        gradients = torch.autograd.grad(parts["loss"], tuple(self.model.parameters()))
        self.assertTrue(all(g.isfinite().all() for g in gradients))

    @torch.inference_mode()
    def test_retain_best_legal_iterate_without_model_update(self):
        generator = torch.Generator()
        before = [p.clone() for p in self.model.parameters()]
        result = self.model.plan(self.inputs, 3, generator.manual_seed(41))
        self.model.refine_steps = 0
        initial = self.model.plan(self.inputs, 3, generator.manual_seed(41))
        self.assertEqual(result.actions.shape, (2, 3, 10, 36))
        torch.testing.assert_close(result.actions, quantize(result.actions))
        torch.testing.assert_close(result.costs, self.model.score(self.inputs, result.actions))
        self.assertTrue((result.costs <= initial.costs).all())
        self.assertTrue((result.costs < initial.costs).any())
        for orig, param in zip(before, self.model.parameters()):
            self.assertIsNone(param.grad)
            self.assertTrue(torch.equal(orig, param))
