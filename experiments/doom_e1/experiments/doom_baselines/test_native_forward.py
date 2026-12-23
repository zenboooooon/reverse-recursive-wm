"""Synthetic checks of the ViT-based LeWM and ActSWM Doom profiles."""
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from .common import Batch, Config, Inputs, quantize, sigreg
from .lewm import ActSWM, LeWM, _stepwise_sigreg


class PaperForwardTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.cfg = Config(profile="paper", dim=192, heads=16)
        self.frames = torch.rand(1, 4, 3, 32, 32)
        self.past = quantize(torch.randn(1, 4, 36))
        self.future = torch.rand(1, 5, 3, 32, 32)
        self.inputs = Inputs(self.frames, self.past, self.future[:, -1])
        self.actions = quantize(torch.randn(1, 5, 36))

    def test_paper_sigreg_reuses_directions_across_time(self):
        observed = torch.randn(3, 5, 192)
        torch.manual_seed(51)
        actual = _stepwise_sigreg(observed, paper=True)
        values = []
        for frame in observed.unbind(1):
            torch.manual_seed(51)
            values.append(sigreg(frame, projections=1024, two_sided=True))
        torch.testing.assert_close(actual, torch.stack(values).mean())

    @torch.no_grad()
    def test_visual_geometry_causal_prediction_and_cem(self):
        for cls, size, patch, tokens in ((LeWM, 224, 14, 257), (ActSWM, 128, 16, 65)):
            with self.subTest(model=cls.__name__):
                model = cls(self.cfg).eval()
                self.assertEqual(model.encoder.size, size)
                self.assertEqual(model.encoder.patch.stride, (patch, patch))
                self.assertEqual(model.encoder.position.shape, (1, tokens, 192))
                self.assertEqual(len(model.encoder.blocks), 12)
                self.assertTrue(all(b.self_attn.num_heads == 3 for b in model.encoder.blocks))
                self.assertEqual(len(model.predictor.blocks), 6)
                for projection in (model.encoder.project, model.predictor.project):
                    self.assertIsInstance(projection[1], nn.BatchNorm1d)
                    self.assertEqual(projection[1].num_features, 2048)
                block = model.predictor.blocks[0]
                self.assertEqual(block.qkv[1].out_features, 3 * 16 * 64)
                self.assertEqual(block.output[1].p, 0.1)
                self.assertEqual(block.modulation[1].weight.count_nonzero().item(), 0)
                # Activate a gate without any optimizer or fit on data.
                nn.init.normal_(block.modulation[1].weight, std=0.1)
                z = model.encoder(self.frames)
                first = model.predictor(z, self.past)
                alternative = self.past.clone()
                alternative[:, -1] = 0
                second = model.predictor(z, alternative)
                torch.testing.assert_close(first[:, :-1], second[:, :-1])
                self.assertGreater((first[:, -1] - second[:, -1]).abs().max().item(), 0)
                # The four state tokens receive their departure commands.
                commands = torch.cat((self.past[:, :1], self.past), dim=1)
                torch.testing.assert_close(first[:, -1], model._step(z, commands))
                plan = model.plan(self.inputs, 2, torch.Generator().manual_seed(17))
                self.assertEqual(plan.actions.shape, (1, 2, 10, 36))
                torch.testing.assert_close(plan.actions, quantize(plan.actions))
                torch.testing.assert_close(model.score(self.inputs, plan.actions), plan.costs)

    def test_actswm_zero_input_dropout_and_frozen_readout(self):
        model = ActSWM(self.cfg)
        self.assertEqual(sum(isinstance(m, nn.SiLU) for m in model.idm), 2)
        self.assertTrue(all(not p.requires_grad for p in model.idm.parameters()))
        nn.init.normal_(model.predictor.blocks[0].modulation[1].weight, std=0.05)
        losses = model.loss(Batch(self.inputs, self.future, torch.zeros_like(self.actions)))
        torch.testing.assert_close(losses["hinge"], torch.tensor(0.3))
        gradients = torch.autograd.grad(losses["idm_observed"] + losses["idm_predicted"],
                                        (model.encoder.patch.weight, model.predictor.action_patch.weight))
        for value in gradients:
            self.assertTrue(torch.isfinite(value).all())
            self.assertGreater(value.abs().max().item(), 0)

    @torch.no_grad()
    def test_lewm_shifted_targets_over_full_context(self):
        model = LeWM(self.cfg).eval()
        nn.init.normal_(model.predictor.blocks[0].modulation[1].weight, std=0.1)
        windows = model.encoder(torch.cat((self.frames, self.future), dim=1))
        commands = torch.cat((self.past, self.actions), dim=1)
        errors = []
        for i in range(5):
            pred = model.predictor(windows[:, i:i+4], commands[:, i+1:i+5])
            errors.append(F.mse_loss(pred, windows[:, i+1:i+5]))
        losses = model.loss(Batch(self.inputs, self.future, self.actions))
        torch.testing.assert_close(losses["prediction"], torch.stack(errors).mean())
        torch.testing.assert_close(losses["loss"], losses["prediction"] + 0.1 * losses["sigreg"])
