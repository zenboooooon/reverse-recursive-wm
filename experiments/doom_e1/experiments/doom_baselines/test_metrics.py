"""Analytic examples for offline ranking, sensitivity and control metrics."""
import unittest

import torch

from .common import Batch, Inputs
from .metrics import branch_accuracy, diagnostics


class ToyModel:
    def encoder(self, images):
        return images[..., :2, 0, 0]

    def score(self, inputs, actions):
        return (inputs.goal[:, None, 0, 0, 0] - actions[:, :, -1, 0]).abs()

    def rollout(self, inputs, actions):
        if inputs.goal.count_nonzero():
            raise AssertionError("Sensitivity probe exposed the target image")
        x = actions[..., 0]
        return torch.stack((x, 1 - x), dim=-1)


def fixture(n=1, horizon=10):
    future = torch.zeros(n, horizon, 3, 1, 1)
    inputs = Inputs(torch.zeros(n, 4, 3, 1, 1), torch.zeros(n, 4, 36), future[:, -1])
    return Batch(inputs, future, torch.zeros(n, horizon, 36))


class MetricTests(unittest.TestCase):
    def test_analytic_control_and_cosine(self):
        batch = fixture()
        batch.future[:, 4, 1] = 1
        batch.future[:, 9, 0] = 1
        batch.actions[..., 0] = 1
        tics = batch.actions.unflatten(-1, (4, 9))
        tics[..., 2] = 127 / 128
        tics[..., 3] = 1
        chosen = tics.clone()
        chosen[..., 2] = -1
        chosen[..., 4] = 1
        chosen[..., 0] = 0
        negatives = torch.zeros(1, 4, 10, 36)
        negatives[:, ::2] = batch.actions[:, None]
        result = diagnostics(ToyModel(), batch, chosen.flatten(-2), negatives)
        self.assertAlmostEqual(result["acc3"], 1 / 2)
        self.assertAlmostEqual(result["acc5"], 1 / 3)
        self.assertEqual(result["cos_gap_5"], -1)
        self.assertEqual(result["cos_gap_10"], 1)
        self.assertEqual(result["cos_noop_5"], 1)
        self.assertEqual(result["cos_recorded_10"], 1)
        self.assertEqual(result["turn_mae_deg"], 180 / 128)
        self.assertEqual(result["move_mae"], 127 / 8)
        self.assertAlmostEqual(result["button_accuracy"], 5 / 6)
        self.assertEqual(result["button_precision"], 0.5)
        self.assertEqual(result["button_recall"], 1)

    def test_short_horizon_and_empty_positive_sets(self):
        batch = fixture(2, 5)
        negatives = torch.zeros(2, 4, 5, 36)
        result = diagnostics(ToyModel(), batch, batch.actions, negatives)
        self.assertAlmostEqual(result["acc3"], 1 / 3)
        self.assertAlmostEqual(result["acc5"], 1 / 5)
        self.assertIsNone(result["button_precision"])
        self.assertIsNone(result["button_recall"])
        self.assertNotIn("cos_gap_10", result)
        with self.assertRaises(ValueError):
            diagnostics(ToyModel(), batch, batch.actions, negatives[:, :2])

    def test_eight_branches_grouped_per_origin(self):
        batch = fixture(16, 5)
        batch.actions[..., 0] = torch.arange(16)[:, None] / 127
        batch.inputs.goal[:, 0, 0, 0] = batch.actions[:, -1, 0]
        self.assertEqual(branch_accuracy(ToyModel(), batch), 1)
        batch.actions.zero_()
        self.assertEqual(branch_accuracy(ToyModel(), batch), 1 / 8)
        batch.inputs.past[15, 1, 0] = 1
        with self.assertRaises(ValueError):
            branch_accuracy(ToyModel(), batch)
