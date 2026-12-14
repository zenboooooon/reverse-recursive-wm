"""Swap one inference condition within each map while scoring the original human goal."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import os
import mlflow
import numpy as np
import torch

from e1_fixed10 import LEVELS, SENSOR_OUT, make_policy
from e1_fixed10_eval import endpoint
from e1_fixed10_sample256 import key, read, sample_blocks
from e1_fixed10_sensors import sample_window
from runtime import exclusive, write
from endpoint_probe import TARGET, execute
from replay import ROOT, ReplayFork, native_to_wire, renderer_context, select_cases


MODES = ("swapped_goal", "swapped_start")


def donor_windows(records):
    """Choose one unique window per recipient without consulting poses or outcomes."""
    maps = defaultdict(lambda: defaultdict(list))
    for level, sid, tick in records:
        maps[level][sid].append((level, sid, tick))
    donors = {}
    for sessions in maps.values():
        if sorted(map(len, sessions.values())) != [3, 3]:
            raise ValueError("Expected two distinct sessions with three test windows each per map")
        for sid, companion in zip(sorted(sessions), reversed(sorted(sessions)), strict=True):
            choices = sorted(sessions[companion])
            for rank, recipient in enumerate(sorted(sessions[sid])):
                donors[recipient] = choices[(rank + 1) % len(choices)]
    assert len(donors) == len(set(donors.values())) == 54
    return donors


def evaluate(workers, run_dir, generator_type):
    out = run_dir / "condition_swap_t1_k256"
    old = read(run_dir / "evaluation.json")
    records = {key(r): r for r in old["trials"]}
    donors = donor_windows(records)
    ckfile = run_dir / "policy.pt"
    with ckfile.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    ck = torch.load(ckfile, map_location="cpu", weights_only=True)
    assert ck.get("generator_type", "transformer") == generator_type and ck["step"] == old["checkpoint_step"]
    model = make_policy(ck["vocab"], sensors=True, generator_type=generator_type).eval()
    model.load_state_dict(ck["model"])
    demos = {(level, sid): (demo, movie) for level, sid, _, demo, movie in select_cases(ROOT, "test", 2, 718, 40)
             if level in LEVELS}
    first = {r["id"] for r in map(json.loads, (ROOT / "training_uv_max.jsonl").read_text().splitlines())
             if r.get("segment_index", 0) == 0}
    segments = {(r["session"], r["demo_sha256"]): r["id"] for r in read(run_dir / "manifest.json")
                if r["split"] == "test" and r["id"] in first}
    recording_ids = {(level, sid): segments[sid, demo["demo_sha256"]] for (level, sid), (demo, _) in demos.items()}
    ctx = renderer_context(ROOT, dsda=TARGET / "dsda-probe")
    identity = dict(checkpoint_sha256=sha, checkpoint_step=ck["step"], run_id=read(run_dir / "mlflow.json")["run_id"],
                    protocol="same-map-other-session-cyclic-next-window-v1", split="heldout", seed=718,
                    candidates=256, repulsion_strength=0, temperature=1, goal_actions=False)

    def case(recipient):
        level, sid, tick = recipient
        other = donors[recipient]
        path = out / "cases" / f"{level}_{sid}_{tick}.json"
        if path.exists():
            prior = read(path)
            if (prior["identity"] != identity or tuple(prior["recipient"]) != recipient or tuple(prior["donor"]) != other
                    or any(len(prior["pools"][mode]["outcomes"]) != 256 for mode in MODES)):
                raise ValueError(f"Existing record differs from requested evaluation: {path}")
            return
        frames, actions = sample_window(recording_ids[level, sid], tick)
        donor_frames, donor_actions = sample_window(recording_ids[other[:2]], other[2])
        pools = {}
        demo, movie = demos[level, sid]
        with TemporaryDirectory() as tmp:
            fork = ReplayFork(ctx, Path(tmp), demo, movie)
            cut = (tick + movie["outgoing_command_offset"]) * 4
            prefix = fork.original[:cut]
            moves = actions[4:].reshape(40, 4)
            human = native_to_wire(moves[:, :3], moves[:, 3])
            assert human == fork.original[cut:cut + 160]
            before, target = execute(fork, prefix, human, fork.original[cut + 160:cut + 168])
            assert before["map"] == target["map"] == demo["start_map"]

            def replay(wire):
                state, end = execute(fork, prefix, bytes.fromhex(wire))
                if state != before:
                    raise ValueError("Counterfactual changed the physical starting state")
                return endpoint(end, target)

            controls = [replay(bytes(160).hex()), replay(human.hex())]
            assert controls == records[recipient]["outcomes"][-2:] and controls[1]["reached"] and controls[1]["distance"] == 0
            cache = dict(zip(records[recipient]["commands"], records[recipient]["outcomes"][:32], strict=True))
            for mode in MODES:
                inputs, history = frames.copy(), actions.copy()
                if mode == "swapped_goal":
                    inputs[-4:] = donor_frames[-4:]
                else:
                    inputs[:4] = donor_frames[:4]
                    history[:4] = donor_actions[:4]
                # Sampling masks every unknown observation and all non-start actions.
                wires, end_cost, path_cost = sample_blocks(model, inputs, history, sid, tick, 0., include_initial=True)
                assert len(wires) == len(end_cost) == len(path_cost) == 256
                for wire in wires:
                    if wire not in cache:
                        cache[wire] = replay(wire)
                pools[mode] = dict(commands=wires, outcomes=[cache[w] for w in wires], costs=end_cost, trajectory_costs=path_cost)
        write(path, dict(identity=identity, recipient=recipient, donor=other, controls=controls, pools=pools))

    with exclusive(out / "eval.lock"):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(case, recipient) for recipient in sorted(records)]
            for count, task in enumerate(as_completed(futures), 1):
                task.result()
                if count % 9 == 0:
                    print(f"Input swaps {count}/54", flush=True)


def metrics(pool):
    hits = np.array([v["reached"] for v in pool["outcomes"]], dtype=bool)
    distance = np.array([v["distance"] for v in pool["outcomes"]])
    assert len(hits) == len(distance) == 256 and np.isfinite(distance).all()
    return dict(any=bool(hits.any()), hits=int(hits.sum()), deterministic=bool(hits[0]),
                trajectory_selected=bool(hits[np.argmin(pool["trajectory_costs"])]),
                position_only=bool(distance.min() <= 36), min_distance=float(distance.min()),
                median_distance=float(np.median(distance)))


def wire_array(pool):
    return np.frombuffer(b"".join(bytes.fromhex(w) for w in pool["commands"]), dtype=np.uint8).reshape(256, 40, 4)


def donor_separation(rows):
    demos = {(level, sid): (demo, movie) for level, sid, _, demo, movie in select_cases(ROOT, "test", 2, 718, 40)
             if level in LEVELS}
    ctx = renderer_context(ROOT, dsda=TARGET / "dsda-probe")
    poses = {}
    for row in rows:
        level, sid, tick = row["recipient"]
        demo, movie = demos[level, sid]
        with TemporaryDirectory() as tmp:
            fork = ReplayFork(ctx, Path(tmp), demo, movie)
            cut = (tick + movie["outgoing_command_offset"]) * 4
            poses[level, sid, tick] = execute(fork, fork.original[:cut], fork.original[cut:cut+160],
                                               fork.original[cut+160:cut+168])
    separation = {}
    for index, when in enumerate(("start", "goal")):
        for row in rows:
            ref = poses[tuple(row["recipient"])][index]
            donor = poses[tuple(row["donor"])][index]
            row[f"donor_{when}_offset"] = endpoint(donor, ref)
        offsets = [row[f"donor_{when}_offset"] for row in rows]
        separation[when] = dict(median_xyz_distance=float(np.median([o["distance"] for o in offsets])),
                                xyz_within_36=sum(o["distance"] <= 36 for o in offsets),
                                same_pose_by_tolerance=sum(o["reached"] for o in offsets))
    return separation


def summarize(run_dir):
    out = run_dir / "condition_swap_t1_k256"
    baseline = run_dir / "sampling_t1_k256"
    base_summary = read(baseline / "summary.json")
    cases = sorted((out / "cases").glob("*.json"))
    summaries = []
    assert len(cases) == base_summary["cases"] == 54 and base_summary["split"] == "heldout"
    for path in cases:
        base = read(baseline / "cases" / path.name)
        result = read(path)
        assert result["controls"] == base["controls"] and tuple(result["recipient"]) == key(base)
        for k in ("temperature", "seed", "goal_actions", "run_id", "checkpoint_sha256", "checkpoint_step"):
            assert result["identity"][k] == base["identity"][k] == base_summary["identity"][k]
        row = dict(recipient=result["recipient"], donor=result["donor"], correct=metrics(base))
        reference_commands = wire_array(base)
        for mode in MODES:
            pool = result["pools"][mode]
            row[mode] = metrics(pool)
            changed = wire_array(pool) != reference_commands
            row[mode]["different_commands"] = int(changed.any(axis=(1, 2)).sum())
            row[mode]["different_tic_fraction_by_field"] = changed.mean(axis=(0, 1)).tolist()
        summaries.append(row)
    binary = ("any", "deterministic", "trajectory_selected", "position_only")
    counts = {}
    paired = {}
    for mode in ("correct", *MODES):
        counts[mode] = {field: sum(r[mode][field] for r in summaries) for field in (*binary, "hits")}
        counts[mode].update({f"case_median_{field}": float(np.median([r[mode][field] for r in summaries]))
                             for field in ("median_distance", "min_distance")})
        if mode != "correct":
            counts[mode]["different_commands"] = sum(r[mode]["different_commands"] for r in summaries)
            fields = np.mean([r[mode]["different_tic_fraction_by_field"] for r in summaries], axis=0)
            counts[mode]["different_tic_fraction_by_field"] = dict(zip(("forward", "side", "yaw", "button"), fields.tolist()))
            paired[mode] = {
                field: dict(gained=sum(r[mode][field] and not r["correct"][field] for r in summaries),
                            lost=sum(r["correct"][field] and not r[mode][field] for r in summaries))
                for field in binary}
    separation = donor_separation(summaries)
    report = dict(identity=result["identity"], cases=54, donor_rule="other session on the same map, cyclic next window by start rank",
                  donor_pose_separation=separation, counts=counts, paired=paired, trials=summaries)
    write(out / "summary.json", report)
    client = mlflow.MlflowClient(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    for mode, values in counts.items():
        for field in ("any", "hits", "deterministic", "trajectory_selected", "position_only"):
            client.log_metric(report["identity"]["run_id"], f"input_swap_v1_k256_{mode}_{field}",
                              values[field], step=report["identity"]["checkpoint_step"])
    print(json.dumps(dict(counts=counts, paired=paired, donor_pose_separation=separation), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("transformer", "history"), default="transformer")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--summarize", action="store_true", help="Compare completed swaps against the original 256 candidates")
    args = parser.parse_args()
    run_dir = SENSOR_OUT if args.model == "transformer" else SENSOR_OUT.with_name(SENSOR_OUT.name + "_history_diffusion")
    if args.summarize:
        summarize(run_dir)
    else:
        if not 1 <= args.workers <= 18:
            parser.error("--workers must be in [1, 18]")
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision("high")
        evaluate(args.workers, run_dir, "history-diffusion" if args.model == "history" else "transformer")
