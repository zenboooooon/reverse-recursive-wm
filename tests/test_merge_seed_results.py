"""Merging summary files requires the six distinct, protocol-matched seed results."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from merge_seed_results import merge
from run_196x512 import CONFIGS, read, write


class MergeResultsTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.seeds = read(CONFIGS / "experiment.json")["training_seeds"]
        baseline = read(CONFIGS / "baseline96.json")
        self.entries = {str(s): dict(standard=baseline[str(s)]["new"],
                                     high_resolution=dict(starts=50, finishes=i, mean_peak_fraction=.5))
                        for i, s in enumerate(self.seeds)}
        self.first = self.root / "a.json"
        self.second = self.root / "b.json"
        self.output = self.root / "comparison.json"
        self.group(self.first, self.seeds[:3])
        self.group(self.second, self.seeds[3:])

    def group(self, path, seeds):
        write(path, dict(training_seeds=seeds, per_seed={str(s): self.entries[str(s)] for s in seeds}))

    def test_matches_combined_totals_from_two_groups_or_individual_results(self):
        report = merge([self.second, self.first], self.output)
        self.assertEqual(report["per_seed"], self.entries)
        self.assertEqual(report["totals"]["high_resolution"],
                         dict(starts=300, finishes=15, mean_peak_fraction=.5))
        self.assertEqual(report["totals"]["standard"]["starts"], 300)
        individual = []
        for seed in self.seeds[:3]:
            path = self.root / f"seed_{seed}" / "comparison.json"
            path.parent.mkdir()
            write(path, self.entries[str(seed)])
            individual.append(path)
        self.assertEqual(merge([*individual, self.second], self.output), report)

    def test_invalid_inputs_preserve_the_existing_output(self):
        self.output.write_text("keep this result")
        for inputs, message in (([self.first], "Missing"), ([self.first, self.first], "duplicate")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                merge(inputs, self.output)
        original = read(self.second)
        for field, value, message in (("high_resolution", dict(starts=58), "50 fresh starts"),
                                      ("standard", self.entries["17"]["standard"], "paired reference")):
            damaged = json.loads(json.dumps(original))
            damaged["per_seed"]["27"][field] = value
            write(self.second, damaged)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                merge([self.first, self.second], self.output)
        self.assertEqual(self.output.read_text(), "keep this result")


if __name__ == "__main__":
    unittest.main()
