"""CPU-only tests for interrupted proposal jobs and chunked LeWAM inference."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from . import propose
from .common import Config, Inputs, pack_wire, quantize
from .lewam import LeWAM
from .sites import Site


class ResumeTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "plans"
        self.args = SimpleNamespace(out=self.out, candidates=2, warmup=1, limit=None, device="cpu",
                                    doom_root=None, extra_bank=None, split="debug90", swap=False,
                                    performance_only=True, seed=17, budget_ms=None, resume=True)
        self.pool = [Site("E1M1", "00000001", "seg", tick, {}, {}) for tick in (4, 8)]
        self.path = self.out / (self.pool[0].name + ".json")
        self.uv = Mock(identity={})
        self.model = Mock()
        self.model.round_sizes.return_value = (1, 1)
        self.info = dict(spec=dict(model="lewm", data={}), checkpoint="sha", step=50000)
        self.start_patch("load_model", return_value=(self.model, self.info))
        self.start_patch("UVData", return_value=self.uv)
        self.start_patch("sites", return_value=self.pool)
        self.generate = self.start_patch("generate", side_effect=self.generate_plan)

    def start_patch(self, name, **kwargs):
        mocked = patch.object(propose, name, **kwargs)
        self.addCleanup(mocked.stop)
        return mocked.start()

    def generate_plan(self, model, obs, k, seed):
        if self.generate.call_count == 3:
            raise RuntimeError("interrupted")
        record = dict(seed=seed, ms=seed, unique=1, selected=1,
                      wires=[bytes(160).hex()] * k, costs=[1., 0.])
        return record, torch.zeros(1, 10, 36)

    def interrupt(self):
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            propose.run(self.args)
        self.assertTrue(self.path.exists())
        self.assertFalse((self.out / "complete.json").exists())

    def test_partial_then_complete(self):
        self.interrupt()
        before = self.path.stat().st_mtime_ns
        self.uv.reset_mock()
        summary = propose.run(self.args)
        self.assertEqual(self.generate.call_count, 5)  # warmup + decision for the missing site only
        self.uv.observation.assert_called_once()
        self.assertEqual(self.path.stat().st_mtime_ns, before)
        self.assertEqual(summary["median_ms"], 24.)
        self.assertEqual(summary, propose.run(self.args))
        self.assertEqual(self.generate.call_count, 5)
        self.args.resume = False
        with self.assertRaises(FileExistsError):
            propose.run(self.args)
        self.args.resume = True
        self.path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed"):
            propose.run(self.args)

    def test_changed_identity_and_incomplete_corruption_rejected(self):
        self.interrupt()
        self.info["checkpoint"] = "other"
        with self.assertRaisesRegex(ValueError, "identity"):
            propose.run(self.args)
        self.info["checkpoint"] = "sha"
        record = json.loads(self.path.read_text())
        record["ms"] += 1
        propose.write_json(self.path, record)
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            propose.run(self.args)
        self.assertEqual(self.generate.call_count, 3)

    def test_reconstruct_for_diagnostics(self):
        actions = quantize(torch.randn(2, 10, 36))
        record = dict(wires=[w.hex() for w in pack_wire(actions)], selected=1)
        self.assertTrue(torch.equal(actions[1:], propose._selected(record, "cpu")))


class ChunkTests(unittest.TestCase):
    def test_chunked_flow_refinement_and_legal_scores(self):
        torch.manual_seed(17)
        model = LeWAM(Config(dim=32, horizon=5), flow_steps=1, refine_steps=2).eval().requires_grad_(False)
        inputs = Inputs(torch.rand(2, 4, 3, 32, 32), quantize(torch.rand(2, 4, 36)),
                        torch.rand(2, 3, 32, 32))
        rng = torch.Generator()
        full = model.plan(inputs, 5, rng.manual_seed(17))
        state = rng.get_state()
        model.candidate_chunk_size = 4
        with patch.object(model.encoder, "forward", wraps=model.encoder.forward) as encoder, \
                patch.object(model, "_cost", wraps=model._cost) as cost:
            split = model.plan(inputs, 5, rng.manual_seed(17))
            self.assertEqual(encoder.call_count, 2)  # one each for history and goal
            self.assertTrue(all(len(call.args[0]) <= 4 for call in cost.call_args_list))
        self.assertTrue(torch.equal(state, rng.get_state()))
        self.assertTrue(torch.equal(full.actions, split.actions))
        torch.testing.assert_close(full.costs, split.costs)
        torch.testing.assert_close(model.score(inputs, split.actions), split.costs)
        self.assertTrue(torch.equal(split.actions, quantize(split.actions)))


if __name__ == "__main__":
    unittest.main()
