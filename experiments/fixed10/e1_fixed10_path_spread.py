"""Measure pairwise separation of executed candidate paths at each decision boundary."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.distance import pdist

from e1_fixed10 import LEVELS
from e1_fixed10_eval import endpoint
from runtime import write
from endpoint_probe import TARGET, execute
from replay import ROOT, ReplayFork, renderer_context, select_cases


def measure(fork, prefix, wire, target, expected):
    start, end = execute(fork, prefix, wire)
    if endpoint(end, target) != expected:
        raise ValueError("Replayed endpoint differs from the candidate evaluation")
    raw = (fork.folder / "fork.gst").read_bytes()
    if raw[:8] != bytes.fromhex("0200000001000000"):
        raise ValueError("Unexpected ghost format")
    ghost = np.frombuffer(raw[8:], dtype="<i4").reshape(-1, 9)
    # Accept a ghost track only when each requested map clock is unambiguous.
    # For a map transition, query the replay probe by consumed command count instead.
    times = start["consumed"] + np.arange(4, 41, 4)
    if (start["episode"], start["map"]) == (end["episode"], end["map"]):
        rows = ghost[np.isin(ghost[:, 8], times) & (ghost[:, 6] == start["map"])]
        if (np.array_equal(rows[:, 8], times)
                and np.array_equal(rows[-1, :3], [end[k] for k in ("x", "y", "z")])):
            return rows[:, [0, 1, 6]].copy()
    points = []
    for i in range(1, 11):
        state = end if i == 10 else execute(fork, prefix, wire[:16 * i])[1]
        points.append([state["x"], state["y"], state["map"]])
    return np.array(points, dtype=np.int32)


def measure_pool(pool_dir, output, reference, workers):
    cases = sorted((pool_dir / "cases").glob("*.json"))
    if len(cases) != 54:
        raise ValueError(f"Expected 54 completed cases in {pool_dir}")
    ctx = renderer_context(ROOT, dsda=TARGET / "dsda-probe")
    demos = {(level, sid): (demo, movie) for level, sid, _, demo, movie in
             select_cases(ROOT, "test", 2, 718, 40) if level in LEVELS}
    output.mkdir(parents=True, exist_ok=True)

    def case(path):
        record = json.loads(path.read_text())
        commands = [bytes.fromhex(w) for w in record["commands"]]
        if len(commands) != 256 or len(record["outcomes"]) != 256:
            raise ValueError("Expected 256 endpoints per case")
        keys = np.array([hashlib.sha256(w).hexdigest() for w in commands])
        dest = output / (path.stem + ".npz")
        saved = {}
        for directory in (reference, output):
            if directory is not None and (directory / dest.name).exists():
                with np.load(directory / dest.name) as data:
                    saved.update(zip(data["keys"], data["paths"], strict=True))
        demo, movie = demos[record["map"], record["session"]]
        with TemporaryDirectory() as tmp:
            fork = ReplayFork(ctx, Path(tmp), demo, movie)
            cut = 4 * (record["start"] + movie["outgoing_command_offset"])
            prefix = fork.original[:cut]
            _, target = execute(fork, prefix, fork.original[cut:cut+160], fork.original[cut+160:cut+168])
            for key, wire, expected in zip(keys, commands, record["outcomes"], strict=True):
                if key not in saved:
                    saved[key] = measure(fork, prefix, wire, target, expected)
        paths = np.stack([saved[k] for k in keys])
        temp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(temp, keys=keys, paths=paths)
        temp.replace(dest)
        spread = []
        same_map_pairs = []
        for positions in paths.transpose(1, 0, 2):
            distances = []
            for level in np.unique(positions[:, 2]):
                xy = positions[positions[:, 2] == level, :2].astype(float) / 65536
                distances.append(pdist(xy))
            pairs = np.concatenate(distances)
            spread.append(float(pairs.mean()))
            same_map_pairs.append(len(pairs))
        return dict(case=path.stem, mean_pair_xy_by_decision=spread,
                    same_map_pairs_by_decision=same_map_pairs)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = []
        for row in executor.map(case, cases):
            rows.append(row)
            if len(rows) % 9 == 0:
                print(f"{pool_dir.name} paths {len(rows)}/54", flush=True)
    by_time = np.array([r["mean_pair_xy_by_decision"] for r in rows])
    summary = dict(cases=54, candidates=256, decisions=list(range(1, 11)),
                   mean_pair_xy_by_decision=by_time.mean(axis=0).tolist(),
                   mean_pair_xy_intermediate=float(by_time[:, :9].mean()), rows=rows)
    if reference is not None:
        prior = json.loads((reference / "summary.json").read_text())
        if [r["case"] for r in prior["rows"]] != [r["case"] for r in rows]:
            raise ValueError("Path measurements refer to different starts")
        old = np.array([r["mean_pair_xy_by_decision"] for r in prior["rows"]])
        delta = (by_time[:, :9] - old[:, :9]).mean(axis=1)
        summary["paired_intermediate"] = dict(
            baseline=float(old[:, :9].mean()), guided=summary["mean_pair_xy_intermediate"],
            mean_change=float(delta.mean()), increased_cases=int((delta > 0).sum()),
            decreased_cases=int((delta < 0).sum()))
    write(output / "summary.json", summary)
    print(f"Mean pairwise separation at decisions 1–9: {summary['mean_pair_xy_intermediate']:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, help="Reuse matching wires at the same start")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    measure_pool(args.pool_dir, args.output, args.reference, args.workers)
