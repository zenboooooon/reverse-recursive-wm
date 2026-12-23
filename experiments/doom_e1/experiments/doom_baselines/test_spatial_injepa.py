"""Synthetic checks for the frozen-grid InJePA profile. No optimizer steps."""
import unittest
from unittest.mock import patch

import torch
from torch import nn

from .common import Batch, Config, Inputs, quantize
from .spatial_injepa import SpatialInJepa, _CosineAttention, _positions


class TinyGrid(nn.Module):
    """Use four rows of synthetic patch tokens per input image."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, 32, 2, stride=2)
        self.calls = 0

    @torch.inference_mode()
    def forward(self, images):
        self.calls += 1
        tokens = self.proj(images.reshape(-1, 3, 4, 4)).flatten(2).transpose(1, 2)
        return tokens.reshape(*images.shape[:-3], 4, 32)


class GridModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.model = SpatialInJepa(Config(profile="paper", dim=32), encoder=TinyGrid())
        self.obs = Inputs(torch.rand(2, 4, 3, 4, 4), quantize(torch.rand(2, 4, 36)),
                          torch.rand(2, 3, 4, 4))

    def test_trainable_budget_matches_table_6_after_doom_io_changes(self):
        with torch.device("meta"):
            model = SpatialInJepa(Config(profile="paper", dim=768, heads=16), encoder=nn.Identity())
        # Original pointwise 4->4, linear 4->3072 and 768->4 classifier.
        extra = 36 * 37 - 4 * 5 + 32 * 3072 + (4 * (255 + 255 + 256 + 6) - 4) * 769
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.assertEqual(trainable, 135_235_064 + extra)

    def test_spatial_supervision_and_gradient_ownership(self):
        model = self.model.train()
        self.assertFalse(model.encoder.training)
        future = torch.cat((torch.rand(2, 4, 3, 4, 4), self.obs.goal[:, None]), dim=1)
        batch = Batch(self.obs, future, quantize(torch.rand(2, 5, 36)))
        terms = model.loss(batch)
        self.assertTrue(all(v.ndim == 0 and v.isfinite() for v in terms.values()))
        # QG supervises action inference, not the sampled posterior.
        self.assertIsNone(torch.autograd.grad(terms["qg"], model.q.out[-1].weight,
                                              allow_unused=True, retain_graph=True)[0])
        self.assertIsNone(torch.autograd.grad(terms["reconstruction"], model.action.projection.weight,
                                              allow_unused=True, retain_graph=True)[0])
        terms["loss"].backward()
        for name, p in model.named_parameters():
            if name.startswith("encoder."):
                self.assertFalse(p.requires_grad)
                self.assertIsNone(p.grad)
            else:
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(p.grad.isfinite().all(), name)

    @torch.no_grad()
    def test_prediction_alignment_and_f_only_scoring(self):
        model = self.model.eval()
        choices = quantize(torch.rand(2, 3, 5, 36))
        pred = model.rollout(self.obs, choices)
        self.assertEqual(pred.shape, (2, 3, 5, 4, 32))
        states = model.encoder(self.obs.frames)
        alternate = Inputs(self.obs.frames, self.obs.past, torch.zeros_like(self.obs.goal))
        torch.testing.assert_close(pred, model.rollout(alternate, choices))
        departures = torch.cat((self.obs.past[:, 1:], choices[:, 0, :1]), dim=1)
        expected = model.f(states, model.action(departures), _positions(states))
        torch.testing.assert_close(pred[:, 0, 0], expected, atol=1e-6, rtol=1e-5)
        with patch.object(model.q, "forward", side_effect=AssertionError("ACC invoked Q")):
            cost = model.score(self.obs, choices)
        target = model.encoder(self.obs.goal)
        torch.testing.assert_close(cost, (pred[:, :, -1] - target[:, None]).abs().mean((-1, -2)))

    @torch.no_grad()
    def test_full_grid_memory_and_chunked_generation(self):
        model = self.model.eval()
        calls = []
        hook = model.q.register_forward_pre_hook(
            lambda m, args: calls.append((args[0].shape, args[2].shape, args[3].clone())))
        plan = model.plan(self.obs, 5, torch.Generator().manual_seed(19))
        hook.remove()
        self.assertEqual(model.encoder.calls, 1)
        self.assertEqual(len(calls), 20)
        for j in (0, 10):
            b = 8 if j == 0 else 2
            for current, memory, latent in calls[j:j + 10]:
                self.assertEqual(current, (b, 4, 32))
                self.assertEqual(memory, (b, 4 * (4 + 1) + 4, 32))
                self.assertTrue(torch.equal(latent, calls[j][2]))
        self.assertEqual(plan.actions.shape, (2, 5, 10, 36))
        self.assertTrue(torch.equal(plan.actions, quantize(plan.actions)))
        self.assertTrue(plan.costs.isfinite().all())
        repeated = model.plan(self.obs, 5, torch.Generator().manual_seed(19))
        self.assertTrue(torch.equal(plan.actions, repeated.actions))
        torch.testing.assert_close(plan.costs, repeated.costs)

    @torch.no_grad()
    def test_proposal_controls_and_attention_temperature(self):
        model = self.model.eval()
        for module in model.q.modules():
            if isinstance(module, _CosineAttention):
                torch.testing.assert_close(2 * module.temp.sigmoid(), torch.full((4,), .3072))
        model.feedback = "proposal"
        with patch.object(model.f, "forward", side_effect=AssertionError("Proposal invoked F")):
            proposal = model.plan(self.obs, 2, torch.Generator().manual_seed(43))
        model.feedback = "posthoc"
        posthoc = model.plan(self.obs, 2, torch.Generator().manual_seed(43))
        self.assertTrue(torch.equal(proposal.actions, posthoc.actions))
        self.assertFalse(torch.equal(proposal.costs, posthoc.costs))
        with self.assertRaises(ValueError):
            _positions(torch.zeros(2, 5, 32))
