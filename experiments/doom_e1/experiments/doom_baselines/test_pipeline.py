"""Selection, serialization and replay contract tests without a game installation."""
import argparse
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from . import Config, Inputs, MODELS, Plan, replay
from .common import pack_wire, quantize
from .propose import generate, load_model
from .replay import endpoint, evaluate_site, InvalidReference, summarize
from .sites import Site
from .train import write_checkpoint


def state(x=0, yaw=0, level=1, **kwargs):
    return dict(x=x, y=0, z=0, yaw_deg=yaw, episode=1, map=level, **kwargs)


class PipelineTests(unittest.TestCase):
    def test_load_checkpoint_with_planner_override(self):
        cfg = Config(dim=32)
        for name in MODELS:
            with self.subTest(model=name), TemporaryDirectory() as folder:
                path = Path(folder) / "latest.pt"
                spec = dict(format=1, model=name, config=asdict(cfg))
                model = MODELS[name](cfg)
                optimizer = torch.optim.AdamW(model.parameters())
                write_checkpoint(path, spec, model, optimizer, 0, torch.device("cpu"))
                args = argparse.Namespace(checkpoint=path,
                                          feedback="posthoc" if name == "injepa" else None,
                                          refine_steps=0 if name == "lewam" else None)
                loaded, info = load_model(args, torch.device("cpu"))
                self.assertEqual(info["step"], 0)
                self.assertEqual(loaded.training, False)
                self.assertTrue(all(not p.requires_grad for p in loaded.parameters()))
                for p, q in zip(loaded.parameters(), model.parameters(), strict=True):
                    self.assertTrue(torch.equal(p, q))
                if name == "lewam":
                    self.assertEqual(loaded.refine_steps, 0)
                if name == "injepa":
                    self.assertEqual(loaded.feedback, "posthoc")

    def test_output_is_the_scored_action(self):
        obs = Inputs(torch.zeros(1, 4, 3, 8, 8), torch.zeros(1, 4, 36), torch.zeros(1, 3, 8, 8))
        sequences = quantize(torch.rand(1, 2, 10, 36))
        with patch.object(MODELS["lewm"], "plan", return_value=Plan(sequences, torch.tensor([[4., 1.]]))):
            model = MODELS["lewm"](Config(dim=32))
            record, chosen = generate(model, obs, 2, 17)
            self.assertEqual(record["selected"], 1)
            self.assertEqual(pack_wire(chosen)[0].hex(), record["wires"][1])
            sequences[0, 0, 0, 0] = 0.5
            with self.assertRaises(ValueError):
                generate(model, obs, 2, 17)

    def test_endpoint_and_missing_denominators(self):
        self.assertTrue(endpoint(state(36, 350), state(yaw=5))["reached"])
        for pose in (state(36.001), state(yaw=344.9), state(level=2), dict(state(), z=37)):
            self.assertFalse(endpoint(pose, state())["reached"])
        self.assertFalse(endpoint(state(), state(), "dead")["reached"])
        self.assertFalse(endpoint(None, state(), "short")["reached"])
        rows = [dict(stats=dict(position_error=x, already_reached=int(i == 0), selected=int(i == 0)))
                for i, x in enumerate([2., None, 4.])]
        summary = summarize(rows)
        self.assertEqual(summary["endpoints"], 2)
        self.assertEqual(summary["position_error"], 3.)
        self.assertEqual(summary["outside_selected"], 0.)
        self.assertEqual(summary["selected"], 1 / 3)

    def test_oracle_never_changes_selection_and_duplicates_keep_their_weight(self):
        before, goal = state(), state(100)
        good, bad = bytes([1, 0, 0, 0]) * 40, bytes(160)
        site = Site("E1M1", "s", "seg", 20, {}, {"outgoing_command_offset": 2})
        record = dict(wires=[good.hex(), bad.hex(), bad.hex()], selected=2, seed=17)
        engine = MagicMock()
        with patch.object(replay, "trace") as trace:
            engine.ReplayFork.return_value.original = bytes(88) + good + bytes(8)
            engine.native_to_wire.return_value = good
            trace.side_effect = lambda fork, prefix, wire, *tail: (before, goal if wire == good else before, None)
            uv = MagicMock()
            uv.__len__.return_value = 1
            uv.plan = [(0, 20)]
            uv.train = [{"id": "train"}]
            uv.commands.return_value = np.zeros((10, 4, 4), dtype=np.int32)
            result = evaluate_site(uv, engine, None, site, record, False)
            stats = result["stats"]
            self.assertEqual(stats["selected"], 0)
            self.assertEqual(stats["oracle"], 1)
            self.assertEqual(stats["selection_gap"], 1)
            self.assertEqual(stats["candidate_success"], 1 / 3)
            self.assertEqual(stats["unique"], 2)
            self.assertEqual(trace.call_count, 4)  # Two teacher checks, two unique candidates.
            selected = evaluate_site(uv, engine, None, site, record, True)["stats"]
            self.assertNotIn("oracle", selected)
            engine.native_to_wire.return_value = bad
            with self.assertRaises(InvalidReference):
                evaluate_site(uv, engine, None, site, record, False)
