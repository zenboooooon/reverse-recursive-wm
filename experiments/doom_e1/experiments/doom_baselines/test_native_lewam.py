"""Synthetic checks for the paper-profile LeWAM, without parameter updates."""
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from .common import Batch, Config, Inputs, quantize
from .lewam import LeWAM
from .spatial_softmax import ResNetKeypoints, spatial_softmax


class NativeLeWAMTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.model = LeWAM(Config(profile="paper", dim=192), flow_steps=2, refine_steps=2).eval()
        self.obs = Inputs(torch.rand(1, 4, 3, 32, 32), torch.zeros(1, 4, 36),
                          torch.rand(1, 3, 32, 32))

    @torch.no_grad()
    def test_backbone_crops_and_coordinate_order(self):
        encoder = self.model.encoder
        self.assertIsInstance(encoder, ResNetKeypoints)
        self.assertEqual(len([m for m in encoder.trunk.modules() if isinstance(m, torch.nn.GroupNorm)
                              and m.num_groups == 16]), 20)
        images = torch.rand(2, 3, 224, 224)
        center = (images[..., 11:213, 11:213] - encoder.mean) / encoder.std
        torch.testing.assert_close(encoder._preprocess(images), center)
        self.assertEqual(encoder(images).shape, (2, 192))
        encoder.train()
        random = encoder._preprocess(images)
        self.assertEqual(random.shape, center.shape)
        self.assertFalse(torch.equal(random, center))
        maps = torch.zeros(1, 3, 3, 5)
        maps[0, 0, 2, 0] = maps[0, 1, 0, 4] = 100
        torch.testing.assert_close(spatial_softmax(maps), torch.tensor([[-1., 1., 0., 1., -1., 0.]]))

    def test_goal_is_for_velocity_only_and_clean_actions_are_private(self):
        # Enable the initially zero AdaLN gates to make mask errors observable.
        for block in self.model.blocks:
            torch.nn.init.normal_(block.modulation.weight, std=.02)
        history = torch.rand(2, 4, 192)
        clean = torch.rand(2, 4, 9, requires_grad=True)
        noisy = torch.rand(2, 8, 9, requires_grad=True)
        goal = torch.rand(2, 192, requires_grad=True)
        flow = dict(noisy=noisy, goal=goal, times=torch.rand(2, 2))
        state, velocity = self.model._predict(history, clean, **flow)
        torch.testing.assert_close(state, self.model._predict(history, clean)[0])
        torch.testing.assert_close(velocity, self.model._predict(history, **flow)[1])
        dg, dc, dn = torch.autograd.grad(velocity[:, :4].sum(), (goal, clean, noisy), retain_graph=True)
        self.assertGreater(dg.abs().sum().item(), 0)
        self.assertEqual(dc.count_nonzero().item(), 0)
        self.assertEqual(dn[:, 4:].count_nonzero().item(), 0)
        dg, dc = torch.autograd.grad(state.sum(), (goal, clean))
        self.assertEqual(dg.count_nonzero().item(), 0)
        self.assertGreater(dc.abs().sum().item(), 0)

    def test_grouped_loss_and_encoder_gradients(self):
        batch = Batch(self.obs, torch.rand(1, 5, 3, 32, 32), quantize(torch.rand(1, 5, 36)))
        loss = self.model.train().loss(batch)
        torch.testing.assert_close(loss["loss"], loss["flow"] + loss["dynamics"] + .04 * loss["sigreg"])
        grads = torch.autograd.grad(loss["loss"], tuple(self.model.parameters()))
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertGreater(grads[list(dict(self.model.named_parameters())).index("encoder.trunk.0.weight")]
                           .abs().sum().item(), 0)

    @torch.inference_mode()
    def test_training_only_scaling_then_legal_scoring(self):
        uv = Mock()
        uv.train = [{"id": "train"}]
        native = np.array([[127, 0, 0, 1], [-127, 0, 0, 0], [100, 10, 0, 2]], dtype=np.int32)
        uv._commands.return_value = native, np.array([True, True, False])
        self.model.fit_action_stats(uv)
        uv._commands.assert_called_once_with("train")
        torch.testing.assert_close(self.model.action_mean,
                                   torch.tensor([0., 0., 0., .5, 0., 0., 0., 0., 0.]).repeat(4))
        torch.testing.assert_close(self.model.action_std,
                                   torch.tensor([1., 1., 1., .5, 1., 1., 1., 1., 1.]).repeat(4))
        result = self.model.plan(self.obs, 2, torch.Generator().manual_seed(41))
        self.assertEqual(result.actions.shape, (1, 2, 10, 36))
        torch.testing.assert_close(result.actions, quantize(result.actions))
        torch.testing.assert_close(result.costs, self.model.score(self.obs, result.actions))
        self.model.refine_steps = 0
        initial = self.model.plan(self.obs, 2, torch.Generator().manual_seed(41))
        self.assertTrue((result.costs <= initial.costs).all())
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
