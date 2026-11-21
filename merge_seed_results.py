"""Combine completed server or per-seed results for the six paired Lighthouse runs."""
import argparse
import json
import math
from pathlib import Path

from run_196x512 import CONFIGS, comparison_totals, read, write


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field {key!r}")
        result[key] = value
    return result


def seed_entries(path):
    try:
        report = json.loads(path.read_text(), object_pairs_hook=unique_fields)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(report, dict):
        raise ValueError(f"{path}: expected a result object")
    if "per_seed" in report:
        entries = report["per_seed"]
        if not isinstance(entries, dict) or not entries:
            raise ValueError(f"{path}: expected a nonempty per_seed mapping")
        if "training_seeds" in report:
            claimed = report["training_seeds"]
            if (not isinstance(claimed, list) or any(type(s) is not int for s in claimed)
                    or sorted(map(str, claimed)) != sorted(entries)):
                raise ValueError(f"{path}: training_seeds differs from per_seed")
        return entries
    if path.name == "comparison.json" and path.parent.name.startswith("seed_"):
        return {path.parent.name.removeprefix("seed_"): report}
    raise ValueError(f"{path}: expected a group summary or seed_N/comparison.json")


def check_scores(seed, entry, baseline, starts):
    if not isinstance(entry, dict):
        raise ValueError(f"Seed {seed}: invalid per-seed entry")
    for key in ("standard", "high_resolution"):
        score = entry.get(key)
        if not isinstance(score, dict) or type(score.get("starts")) is not int or score["starts"] != starts:
            raise ValueError(f"Seed {seed}: expected {starts} fresh starts for {key}")
        finishes = score.get("finishes")
        fraction = score.get("mean_peak_fraction")
        if type(finishes) is not int or not 0 <= finishes <= starts:
            raise ValueError(f"Seed {seed}: invalid finish count for {key}")
        if type(fraction) not in (float, int) or not 0 <= fraction <= 1 or not math.isfinite(fraction):
            raise ValueError(f"Seed {seed}: invalid mean peak fraction for {key}")
    if entry["standard"] != baseline:
        raise ValueError(f"Seed {seed}: recorded 96-pixel result differs from its paired reference")


def merge(inputs, output):
    seeds = read(CONFIGS / "experiment.json")["training_seeds"]
    expected = {str(seed) for seed in seeds}
    baselines = read(CONFIGS / "baseline96.json")
    starts = len(read(CONFIGS / "evaluation.json")["fresh_starts"])
    entries = {}
    for path in inputs:
        if path.resolve() == output.resolve():
            raise ValueError("Choose an output separate from the input files")
        for seed, entry in seed_entries(path).items():
            if seed not in expected:
                raise ValueError(f"{path}: unexpected training seed {seed!r}")
            if seed in entries:
                raise ValueError(f"{path}: duplicate result for seed {seed}")
            check_scores(seed, entry, baselines[seed]["new"], starts)
            entries[seed] = entry
    if set(entries) != expected:
        missing = ", ".join(str(s) for s in seeds if str(s) not in entries)
        raise ValueError(f"Missing results for training seeds {missing}")
    ordered = {str(s): entries[str(s)] for s in seeds}
    report = dict(per_seed=ordered, totals=comparison_totals(ordered))
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, metavar="RESULT",
                        help="Group summary.json or individual seed_N/comparison.json files")
    parser.add_argument("--out", required=True, type=Path, help="Destination for the combined comparison.json")
    args = parser.parse_args()
    try:
        report = merge(args.inputs, args.out)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Wrote {args.out}")
    print(json.dumps(report["totals"], indent=2))


if __name__ == "__main__":
    main()
