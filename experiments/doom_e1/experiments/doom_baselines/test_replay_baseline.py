"""Exercise the BASELINE.md replay contract on synthetic plans without invoking DSDA."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from . import replay_baseline as replay
from .sites import Site


class BaselineReplayTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.args = SimpleNamespace(doom_root=root, plans=root / "plans", out=root / "results", workers=1)
        self.args.plans.mkdir()
        self.site = Site("E1M1", "10000001", "segment", 20, {}, dict(outgoing_command_offset=2))
        self.human = bytes([1, 0, 0, 0]) * 40
        self.idle = bytes(160)
        self.plan = dict(site=self.site.name, goal=self.site.name, unique=2,
                         seed=17 + int(self.site.session, 16) + self.site.tick,
                         selected=1, ms=1.5, costs=[1., 0., 1., 2.],
                         wires=[w.hex() for w in [self.human, self.idle, self.human, self.human]])
        self.info = dict(split="debug90", seed=17, candidates=4, sites=[self.site.name], swap=False,
                         spec=dict(data={}, config=dict(horizon=10)))
        self.save_plans()
        probe = root / "probe"
        probe.write_bytes(b"probe")
        self.uv = SimpleNamespace(root=root, identity={}, commands=Mock(return_value=np.zeros((10, 4, 4))))
        self.before = dict(consumed=22, x=0)
        self.target = dict(consumed=62, x=100)
        self.miss = dict(consumed=62, x=0)
        fork = SimpleNamespace(original=bytes(88) + self.human + bytes(8))
        engine = Mock()
        engine.ReplayFork.return_value = fork
        engine.native_to_wire.return_value = self.human
        self.runtime = SimpleNamespace(engine=engine, ctx=object(), probe=probe, executable=probe,
                                       execute=Mock(return_value=(self.before, self.target)),
                                       batch=Mock(return_value=(self.before, [self.target, self.miss])),
                                       endpoint=lambda s, t: dict(reached=s["x"] == t["x"], heading=0.,
                                                                  distance=abs(s["x"] - t["x"])))
        self.enterContext(patch.multiple(replay, K=4, N_SITES=1, UVData=Mock(return_value=self.uv),
                                         sites=Mock(return_value=[self.site]),
                                         _runtime=Mock(return_value=self.runtime)))

    def save_plans(self):
        folder = self.args.plans
        replay.write_json(folder / "identity.json", self.info)
        name = self.site.name
        path = folder / (name + ".json")
        replay.write_json(path, self.plan)
        self.done = dict(identity=replay.digest(folder / "identity.json"), plans={name: replay.digest(path)})
        replay.write_json(folder / "complete.json", self.done)

    def test_preserves_prior_selection_and_occurrences(self):
        out = self.args.out
        summary = replay.run(self.args)
        self.assertEqual(self.runtime.batch.call_args.args[2], [self.human.hex(), self.idle.hex()])
        self.assertEqual(summary["oracle_count"], 1)
        self.assertEqual(summary["selected_count"], 0)
        self.assertEqual(summary["hits"], 3)
        self.assertEqual(summary["total_candidates"], 4)
        self.assertEqual(summary["candidate_success"], .75)
        self.assertEqual(summary["unique_replays"], 2)
        with np.load(out / (self.site.name + ".npz")) as saved:
            np.testing.assert_array_equal(saved["hits"], [True, False, True, True])
            self.assertEqual(int(saved["selected"]), 1)
        with (out / "selected90.csv").open() as f:
            row = next(csv.DictReader(f))
        self.assertEqual(row["site"], "test_" + self.site.name)
        self.assertEqual(row["index"], "1")
        self.assertEqual(row["wire_hex"], self.idle.hex())
        self.assertEqual(json.loads((out / "status.json").read_text())["state"], "complete")

    def test_resume_reuses_only_authenticated_completed_sites(self):
        # Simulate a failure during final aggregation after the site was committed.
        with patch.object(replay, "_write_csv", side_effect=OSError("simulated")):
            with self.assertRaises(OSError):
                replay.run(self.args)
        self.assertFalse((self.args.out / "summary.json").exists())
        self.assertEqual(json.loads((self.args.out / "status.json").read_text())["state"], "failed")
        summary = replay.run(self.args)
        self.assertEqual(summary["count"], 1)
        self.runtime.batch.assert_called_once()
        self.runtime.probe.write_bytes(b"different probe")
        with self.assertRaisesRegex(ValueError, "another experiment"):
            replay.run(self.args)

    def test_changed_plan_or_invalid_prefix_fails_closed(self):
        (self.args.plans / (self.site.name + ".json")).write_text("{}")
        with self.assertRaisesRegex(ValueError, "Changed saved proposals"):
            replay.run(self.args)
        self.runtime.batch.assert_not_called()
        self.save_plans()
        self.runtime.batch.return_value = (dict(self.before, x=42), [self.target, self.miss])
        with self.assertRaisesRegex(RuntimeError, "alignment"):
            replay.run(self.args)
        self.assertFalse((self.args.out / "summary.json").exists())

    def test_rejects_swapped_and_incomplete_plans(self):
        for invalid in (dict(seed=4), dict(candidates=3), dict(swap=True), dict(sites=[]), dict(split="dev")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                replay._check_sites(dict(self.info, **invalid), self.done, [self.site])
        self.plan["seed"] += 1
        self.save_plans()
        with self.assertRaisesRegex(ValueError, "Invalid preselected"):
            replay.run(self.args)
        self.runtime.batch.assert_not_called()

