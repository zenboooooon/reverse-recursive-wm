"""Condition generation on supplied goal actions while keeping dynamics scores image-goal based."""
import unittest
from unittest.mock import patch

import torch

from e1_fixed10 import HumanWM
from e1_fixed10_history import HistoryDiffusionWM


class GoalActionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        torch.manual_seed(32)
        cls.model = HistoryDiffusionWM([[-1,1]] * 4).eval()
        cls.rgb = torch.randint(0, 256, (1,14,3,96,96), dtype=torch.uint8)
        cls.commands = torch.randint(0, 4, (1,14,4,4), dtype=torch.int32)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def propose(self, rgb, actions, **options):
        return self.model.propose(rgb,actions,torch.Generator().manual_seed(23),
                                  count=3,scoring="both",**options)

    def test_condition_forwarded_and_ranking_goal_unchanged(self):
        model = self.model
        with torch.no_grad():
            states, masked_goal = model.encode(self.rgb,self.commands)
        self.assertFalse(torch.equal(states[:, -1],masked_goal))
        # Fix the sampled path to isolate which latent is used for scoring.
        path = torch.randn(3,11,512)
        with patch.object(model, "sample_bridge", return_value=path) as bridge:
            baseline = self.propose(self.rgb,self.commands)
            torch.testing.assert_close(bridge.call_args.args[1],masked_goal.expand(3,-1))
            conditioned = self.propose(self.rgb,self.commands,goal_actions=True)
            torch.testing.assert_close(bridge.call_args.args[1],states[:, -1].expand(3,-1))
        for x, y in zip(baseline,conditioned,strict=True):
            torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_only_endpoint_windows_enter_conditioned_generation(self):
        middle_rgb = self.rgb.clone()
        middle_rgb[:,4:-4] = 255-middle_rgb[:,4:-4]
        middle_actions = self.commands.clone()
        middle_actions[:,4:-4] += 9
        reference = self.propose(self.rgb,self.commands,goal_actions=True)
        changed = self.propose(middle_rgb,middle_actions,goal_actions=True)
        for x,y in zip(reference,changed,strict=True):
            torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_transformer_movement_guidance_keeps_endpoints_center_and_rng(self):
        model = HumanWM([[-1, 1]] * 4).eval()
        current, goal = torch.randn(2, 1, 512).expand(-1, 5, -1)
        rng = torch.Generator().manual_seed(718)
        with torch.inference_mode():
            original = model.sample_bridge(current, goal, rng, 1., 10)
            baseline_rng = rng.get_state()
            rng.manual_seed(718)
            guided = model.sample_bridge(current, goal, rng, 1., 10, repulsion_strength=0.05)
            self.assertTrue(torch.equal(rng.get_state(), baseline_rng))
            self.assertTrue(torch.equal(original[0], guided[0]))
            self.assertTrue(torch.equal(current, guided[:, 0]))
            self.assertTrue(torch.equal(goal, guided[:, -1]))
            # Test the actual pairwise IDM probabilities under a fixed reference bandwidth.
            def squared_distance(path):
                fields = model.fields(path[1:, :-1])
                motion = torch.cat([v.softmax(-1).mean(-2) for v in fields[:3]], dim=-1)
                return torch.pdist(motion.flatten(1)).square()
            before, after = squared_distance(original), squared_distance(guided)
            bandwidth = 2 * before.median().clamp_min(1e-8)
            self.assertLess((-after / bandwidth).exp().sum(), (-before / bandwidth).exp().sum())


if __name__ == "__main__":
    unittest.main()
