"""Split the six reference training seeds across servers without changing the protocol."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_196x512 as runner


class SeedGroupsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recipe = runner.read(runner.CONFIGS / "experiment.json")
        cls.refs = [17, 18, 19, 27, 28, 29]

    def test_defaults_and_single_seed_remain_compatible(self):
        for argv, expected in (
            (["all"], self.refs), (["train"], [17]), (["validate"], [17]),
            (["evaluate", "--seed", "29"], [29]), (["all", "--seed", "18"], [18]),
        ):
            with self.subTest(argv=argv):
                self.assertEqual(runner.parse_args(self.recipe, argv).training_seeds, expected)

    def test_rejects_nonreference_seeds_duplicates_and_ambiguous_options(self):
        for argv in (
            ["all", "--seed", "0"], ["all", "--seeds", "17", "42"],
            ["all", "--seeds", "17", "17"],
            ["all", "--seed", "17", "--seeds", "18", "19"],
            ["train", "--seeds", "17", "18"],
        ):
            with self.subTest(argv=argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                runner.parse_args(self.recipe, argv)

    def test_two_servers_receive_disjoint_training_seeds_and_the_same_teacher_recipe(self):
        dispatched = []
        for group in ([17, 18, 19], [27, 28, 29]):
            with self.subTest(group=group), TemporaryDirectory() as tmp:
                work = Path(tmp).resolve()
                data = work / "data"
                runner.write(work / "source.json", {"arguments": {"data": "data"}})
                argv = ["run_196x512.py", "all", "--seeds", *map(str, group), "--device", "cpu",
                        "--work-dir", str(work)]
                with patch.object(sys, "argv", argv), patch.dict("os.environ"), \
                        patch.object(runner, "game_environment", return_value="game-python"), \
                        patch.object(runner, "collect") as collect, patch.object(runner, "run_all") as run:
                    runner.main()
                collect.assert_called_once_with(work, data, self.recipe, "game-python", 6)
                run.assert_called_once_with(work, data, self.recipe, group, "cpu", 8)
                dispatched.extend(run.call_args.args[3])
        self.assertEqual(dispatched, self.refs)

    def test_each_group_keeps_its_paired_totals_and_the_six_seed_report(self):
        high = dict(starts=50, finishes=25, mean_peak_fraction=.7)
        standard = dict(starts=50, finishes=15, mean_peak_fraction=.6)
        results = {s: dict(high_resolution=high, standard=standard) for s in self.refs}
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            canonical = runner.write_group_summary(root, self.refs, self.refs, results)
            self.assertEqual(canonical, root / "comparison.json")
            canonical_before = canonical.read_bytes()
            paths = set()
            for seeds in (self.refs[:3], self.refs[3:]):
                group = {s: results[s] for s in seeds}
                path = runner.write_group_summary(root, self.refs, seeds, group)
                paths.add(path)
                summary = runner.read(path)
                self.assertEqual(set(summary["per_seed"]), {str(s) for s in seeds})
                for name, count in (("standard", 45), ("high_resolution", 75)):
                    self.assertEqual(summary["totals"][name]["starts"], 150)
                    self.assertEqual(summary["totals"][name]["finishes"], count)
                self.assertEqual(runner.write_group_summary(root, self.refs, seeds[::-1], group), path)
            self.assertEqual(len(paths), 2)
            self.assertNotIn(canonical, paths)
            self.assertEqual(canonical.read_bytes(), canonical_before)


if __name__ == "__main__":
    unittest.main()
