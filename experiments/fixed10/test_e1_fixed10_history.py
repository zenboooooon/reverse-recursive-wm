"""Regression checks for single-state action readout in the ten-decision E1 bridge."""
import unittest
from unittest.mock import patch

import torch

from e1_fixed10_history import HistoryDiffusionWM, OverlapTransformerWM, StartReconstructionWM


class HistoryDiffusionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        torch.manual_seed(17)
        cls.model = HistoryDiffusionWM([[-1, 1], [-1, 0, 1], [-256, 256], [0, 1, 2, 3]])

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_labels_align_with_each_state_including_final_command(self):
        commands = torch.arange(2 * 14 * 4 * 4).reshape(2, 14, 4, 4)
        history = self.model.history_targets(commands)
        self.assertEqual(history.shape, (2, 11, 4, 4, 4))
        for t in range(11):
            torch.testing.assert_close(history[:, t], commands[:, t:t+4])
        torch.testing.assert_close(history[:, 1:, -1], commands[:, 4:])
        torch.testing.assert_close(history[:, :-1, 1:], history[:, 1:, :-1])

    def test_consistency_only_compares_three_shifted_slots_within_a_trajectory(self):
        generator = torch.Generator().manual_seed(17)
        fields = []
        for width in self.model.sizes:
            # The two candidates intentionally follow different action distributions.
            commands = torch.randn((2, 14, 4, width), generator=generator)
            fields.append(torch.stack([commands[:, i:i+4] for i in range(11)], dim=1))
        js = self.model.overlap_js
        self.assertAlmostEqual(js(fields).item(), 0., places=6)
        fields[0][:, -1, -1] = torch.randn(2, 4, self.model.sizes[0], generator=generator)
        self.assertAlmostEqual(js(fields).item(), 0., places=6)
        fields[0][:, -1, :-1] = -fields[0][:, -1, :-1]
        self.assertGreater(js(fields).item(), 0.)

    def test_path_order_and_readout_include_the_action_bearing_endpoint(self):
        model = self.model.eval()
        current = torch.randn(2, 512)
        goal_image = torch.randn(2, 512)
        sampled = torch.randn(2, 10, 512)
        with patch.object(model.diffusion, "unroll", return_value=sampled):
            path = model.diffusion_path(current, goal_image, torch.zeros_like(sampled))
        torch.testing.assert_close(path[:, 0], current)
        torch.testing.assert_close(path[:, 1:], sampled.flip(1))
        self.assertFalse(torch.equal(path[:, -1], goal_image))
        for newest, all_slots in zip(model.fields(path), model.history_fields(path[:, 1:]), strict=True):
            torch.testing.assert_close(newest, all_slots[:, :, -1])
            self.assertEqual(newest.shape[:3], (2, 10, 4))

    def test_movement_repulsion_reduces_readout_similarity_without_moving_end_or_center(self):
        model = self.model.eval()
        states = torch.randn(8, 10, 512, generator=torch.Generator().manual_seed(718))
        def squared_distances(states):
            fields = model.history_fields(states[1:, 1:])
            movement = [field[:, :, -1].softmax(-1).mean(-2) for field in fields[:3]]
            return torch.pdist(torch.cat(movement, -1).flatten(1)).square()
        with torch.inference_mode():
            shift = model.movement_repulsion(states, strength=0.05, temperature=1.)
            self.assertEqual(shift[0].count_nonzero().item(), 0)
            self.assertEqual(shift[:, 0].count_nonzero().item(), 0)
            before = squared_distances(states)
            after = squared_distances(states + 0.1 * shift)
            bandwidth = 2 * before.median()
            self.assertLess((-after / bandwidth).exp().sum(), (-before / bandwidth).exp().sum())
            self.assertEqual(model.movement_repulsion(states[:2], strength=0.05, temperature=1.).count_nonzero(), 0)

    def test_guided_sampling_keeps_center_and_rng_stream(self):
        model = self.model.eval()
        s = torch.randn(1, 512).expand(5, -1)
        g = torch.randn(1, 512).expand_as(s)
        with torch.inference_mode():
            rng = torch.Generator().manual_seed(718)
            independent = model.sample_bridge(s, g, rng, 1., 10)
            expected_rng = rng.get_state()
            rng.manual_seed(718)
            guided = model.sample_bridge(s, g, rng, 1., 10, repulsion_strength=0.05)
        self.assertTrue(torch.equal(rng.get_state(), expected_rng))
        self.assertTrue(torch.equal(independent[0], guided[0]))
        self.assertTrue(torch.isfinite(guided).all())
        self.assertFalse(torch.equal(independent[1:], guided[1:]))

    def test_generated_history_supervises_all_ten_states_and_the_readout(self):
        model = self.model.train()
        target_states = torch.randn(2, 11, 512, requires_grad=True)
        masked_goal = torch.randn(2, 512, requires_grad=True)
        commands = torch.ones(2, 14, 4, 4, dtype=torch.int32)
        commands[..., 2] = 256
        paths = []
        generate = model.diffusion_path

        def capture_path(*args):
            result = generate(*args)
            paths.append(result)
            return result

        with patch.object(model, "encode", return_value=(target_states, masked_goal)), \
                patch.object(model, "diffusion_path", side_effect=capture_path):
            loss, metrics = model.objective(None, commands)
        self.assertTrue(torch.isfinite(loss))
        grad, = torch.autograd.grad(metrics["history_generated_ce"], paths[0], retain_graph=True)
        self.assertTrue((grad[:, 1:].abs().sum(-1) > 0).all())
        loss.backward()
        for module in (model.history_readout, model.diffusion):
            grads = [p.grad for p in module.parameters()]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(g.abs().sum().item() for g in grads), 0.)
        model.zero_grad(set_to_none=True)

    def test_endpoint_conditioning_cannot_read_middle_frames_or_future_actions(self):
        model = self.model.eval()
        rgb = torch.randint(0, 256, (1, 14, 3, 96, 96), dtype=torch.uint8)
        actions = torch.randint(0, 5, (1, 14, 4, 4), dtype=torch.int32)
        altered_rgb = rgb.clone()
        altered_rgb[:, 4:-4] = 255 - altered_rgb[:, 4:-4]
        altered_actions = actions.clone()
        altered_actions[:, 4:] += 3
        def propose(frames, commands):
            return model.propose(frames, commands, torch.Generator().manual_seed(19),
                                 count=3, temperature=1., scoring="both")
        original = propose(rgb, actions)
        altered = propose(altered_rgb, altered_actions)
        self.assertEqual(original[0].shape, (3, 10, 4, 4))
        self.assertEqual(original[1].shape, (3,))
        self.assertEqual(original[2].shape, (3,))
        for x, y in zip(original, altered, strict=True):
            self.assertTrue(torch.isfinite(x).all())
            torch.testing.assert_close(x, y, rtol=0., atol=0.)

    def test_start_reconstruction_supervises_every_generated_reverse_state(self):
        model = StartReconstructionWM([[-1, 0, 1]] * 4).eval()
        generated = []
        def save_state(module, inputs, output):
            generated.append(output)
        hooks = [offset.register_forward_hook(save_state) for offset in model.offsets]
        self.addCleanup(lambda: [hook.remove() for hook in hooks])
        current = torch.randn(2, 512)
        path, losses = model.training_bridge(current, torch.randn_like(current), torch.randn(2, 11, 512), 10)
        self.assertEqual(len(generated), 9)
        grads = torch.autograd.grad(losses["start_reconstruction_mse"], generated)
        self.assertTrue(all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads))
        interior = path[:, 1:-1].detach().requires_grad_()
        target = current.detach().requires_grad_()
        error = model.start_reconstruction_error(interior, target)
        torch.testing.assert_close(error.mean(), losses["start_reconstruction_mse"])
        g, t = torch.autograd.grad(error.sum(), (interior, target), allow_unused=True)
        self.assertTrue((g.abs().sum(-1) > 0).all())
        self.assertIsNone(t)

    def test_start_scoring_preserves_candidates_and_uses_the_guided_path(self):
        model = StartReconstructionWM([[-1, 0, 1]] * 4).eval()
        states = torch.randn(1, 11, 512)
        goal = torch.randn(1, 512)
        def sample(scoring):
            return model.propose(None, None, torch.Generator().manual_seed(29), count=5,
                                 repulsion_strength=0.05, scoring=scoring)
        with patch.object(model, "encode", return_value=(states, goal)):
            regular = sample("both")
            with patch.object(model, "start_reconstruction_error", wraps=model.start_reconstruction_error) as score:
                scored = sample("both_with_start")
        for original, actual in zip(regular, scored[:3], strict=True):
            torch.testing.assert_close(actual, original, rtol=0, atol=0)
        start = states[:, 0].expand(5, -1)
        with torch.no_grad():
            path = model.sample_bridge(start, goal.expand_as(start), torch.Generator().manual_seed(29),
                                       1., 10, repulsion_strength=0.05)
        interior, target = score.call_args.args
        torch.testing.assert_close(interior, path[:, 1:-1])
        torch.testing.assert_close(target, start)
        torch.testing.assert_close(scored[3], model.start_reconstruction_error(interior, target))

    def test_transformer_auxiliary_history_uses_shifted_pairs_and_real_terminal(self):
        model = OverlapTransformerWM([[-1, 0, 1]] * 4)
        states = torch.randn(2, 11, 512, requires_grad=True)
        path = torch.randn(2, 11, 512, requires_grad=True)
        commands = torch.randint(-1, 2, (2, 14, 4, 4))
        terms = model.auxiliary_losses(states, path, commands)
        expected = model.history_fields(torch.cat((states[:, :1], path[:, 1:-1], states[:, -1:]), dim=1))
        torch.testing.assert_close(terms["overlap_js"], model.overlap_js(expected))
        grad, = torch.autograd.grad(terms["overlap_js"], path)
        self.assertTrue((grad[:, 1:-1].abs().sum(-1) > 0).all())
        self.assertEqual(grad[:, -1].count_nonzero().item(), 0)
        # Action execution still consumes pairs through the unmodified IDM.
        self.assertTrue(torch.equal(torch.cat(model.fields(path), dim=-1).flatten(2), model.action_logits(path)))


if __name__ == "__main__":
    unittest.main()
