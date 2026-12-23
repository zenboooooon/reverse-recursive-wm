"""CPU contract tests. No weight updates or asset downloads."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from . import Batch, Inputs
from .compare import table
from .metrics import diagnostics
from .profiles import config_for, make_model
from .spatial_injepa import SpatialInJepa
from .test_spatial_injepa import TinyGrid
from .train import lr_scale, microbatches, optimization, optimizer_for
from .vjepa import FrozenImageEncoder, _preprocess


class ProfileTests(unittest.TestCase):
    def test_defaults_and_frozen_credential(self):
        for name, d, heads in [("lewm", 192, 16), ("actswm", 192, 16),
                               ("lewam", 192, 4), ("injepa", 768, 16)]:
            cfg = config_for(name)
            self.assertEqual((cfg.profile, cfg.dim, cfg.heads), ("paper", d, heads))
            self.assertEqual(config_for(name, "common", dim=32).dim, 32)
            with self.assertRaises(ValueError):
                config_for(name, channels=5)
        with self.assertRaisesRegex(ValueError, "vjepa-weights"):
            make_model("injepa", config_for("injepa"))
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "invalid.pt"
            bad.write_bytes(b"untrusted")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                FrozenImageEncoder(bad)

    def test_image_input_and_resize(self):
        x = torch.zeros(2, 3, 192, 192)
        x[1] = 1
        out = _preprocess(x)
        self.assertEqual(out.shape, (2, 3, 1, 384, 384))
        torch.testing.assert_close(out[:, 0, 0, 80, 80], (torch.arange(2) - .485) / .229)

    def test_spatial_optimizer_schedule_and_diagnostics(self):
        recipe = optimization("injepa", config_for("injepa"), 20000)
        self.assertEqual((recipe["warmup"], recipe["schedule"]), (500, 50000))
        self.assertEqual(lr_scale(500, 50000, 500), 1)
        self.assertGreater(lr_scale(20000, 50000, 500), 0)
        model = SpatialInJepa(config_for("injepa", "common", dim=32), encoder=TinyGrid()).eval()
        opt = optimizer_for(model, True, recipe)
        self.assertAlmostEqual(opt.param_groups[0]["peak"], 2e-4)
        self.assertAlmostEqual(opt.param_groups[1]["peak"], 3e-4)
        group_ids = [id(p) for g in opt.param_groups for p in g["params"]]
        self.assertCountEqual(group_ids, [id(p) for p in model.parameters() if p.requires_grad])
        futures = torch.rand(2, 5, 3, 4, 4)
        inputs = Inputs(torch.rand(2, 4, 3, 4, 4), torch.zeros(2, 4, 36), futures[:, -1])
        batch = Batch(inputs, futures, torch.zeros(2, 5, 36))
        parts = list(microbatches(batch, 1))
        self.assertEqual(len(parts), 2)
        torch.testing.assert_close(parts[1].inputs.goal, futures[1:, -1])
        metrics = diagnostics(model, batch, batch.actions, torch.zeros(2, 4, 5, 36))
        self.assertAlmostEqual(metrics["cos_gap_5"], 0.)
        self.assertAlmostEqual(metrics["acc5"], 0.2)

    def test_comparison_requires_identical_replays(self):
        with TemporaryDirectory() as tmp:
            folders = [Path(tmp) / m for m in ("first", "second")]
            for folder in folders:
                folder.mkdir()
                def write(name, obj):
                    (folder / (name + ".json")).write_text(json.dumps(obj))
                spec = dict(model=folder.name, seed=17, config=dict(channels=3, history=4, horizon=10))
                info = dict(sites=["A"], split="dev", seed=17, hardware="cpu", step=1, spec=spec,
                            candidates=1, options={}, swap=False)
                write("system", info)
                write("excluded", {})
                write("identity", dict(probe="demo"))
                stats = dict(selected=1, position_error=0, already_reached=0)
                row = dict(site="A", goal="A", start=0, target=1, stats=stats)
                write("A", row)
                write("summary", dict(count=1, selected=1, map_mean_selected=1, outside_selected=1,
                                      median_ms=1., p95_ms=1.))
            self.assertIn("100.0%", table(folders))
            write("A", dict(row, target=2))
            with self.assertRaises(ValueError):
                table(folders)
            write("A", row)
            write("system", dict(info, step=0))
            with self.assertRaises(ValueError):
                table(folders)
