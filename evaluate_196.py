"""Evaluate the selected joint policy on the 50 new and eight historical starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
from statistics import mean
import tempfile

from play import play, sha256
from run_196x512 import read, write


def validate_selected(folder, data_root, device):
    cfg = read(folder / "config.json")
    training = read(folder / "training.json")
    args = argparse.Namespace(**cfg["arguments"])
    args.device = device or args.device
    digest = sha256(folder / "policy.pt")
    path = folder / "selected_validation.json"
    if path.is_file():
        cached = read(path)
        if cached["checkpoint_sha256"] == digest and cached.get("device") == args.device:
            return cached["losses"]
    import numpy as np
    import torch

    from train import STKPolicy, clipped_short_intervals, load_episodes, wm_batch
    from validation import validate

    best = min(training["inverse_dev"], key=lambda row: row["loss"])
    if best["step"] != training["selected_inverse_update"]:
        raise ValueError("Selected update does not match the best validation loss")
    manifest = [cfg["episodes"]["train"][0], *cfg["episodes"]["dev"]]
    torch.set_num_threads(args.threads)
    data = load_episodes(data_root, {r["file"]: r["sha256"] for r in manifest}, 196)
    policy = STKPolicy.load(folder / "policy.pt", device=args.device)
    if policy.model.width != 512 or policy.model.encoder.config.image_size != 196:
        raise ValueError("Expected 512-dimensional embeddings and 196-pixel images")
    rng = np.random.default_rng(376653)
    reference = data["train"][0]
    refs = {reference.description["track"]: (np.maximum.accumulate(reference.progress), 0)}
    with torch.inference_mode():
        wm = []
        for _ in range(4):
            draws = clipped_short_intervals(data["dev"], rng, args.world_batch, args.goal_steps)
            batch = wm_batch(data["dev"], draws, policy.model.wm.schedule[:-1])
            wm.append(float(policy.model.losses(batch, online_microbatch=8, target_microbatch=8)["video_stage"]))
        action = validate(policy.model, policy.inverse, data["train"], data["dev"], refs,
                          args, torch.device(args.device), "inverse")
    if abs(action - best["loss"]) >= 1e-5 and args.device == cfg["arguments"]["device"]:
        raise ValueError(f"Selected policy action loss {action} differs from recorded loss {best['loss']}")
    losses = {"wm_stage": mean(wm), "action": action}
    write(path, dict(checkpoint_sha256=digest, device=args.device, update=best["step"], losses=losses))
    return losses


def run_race(args, expected):
    directory = args.out
    if not directory.exists():
        with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".recording-") as tmp:
            stage = Path(tmp) / "race"
            stage.mkdir()
            write(stage / "result.json", play(args, stage))
            stage.rename(directory)
    result = read(directory / "result.json")
    for key, value in expected.items():
        if result.get(key) != value:
            raise ValueError(f"Evaluation result differs at {directory}, field {key}")
    for key in ("video", "decisions"):
        if not (directory / result[key]).is_file():
            raise ValueError(f"Incomplete evaluation output in {directory}")
    return dict(seed=args.seed, offset_m=args.start_offset_m, yaw_deg=args.start_yaw_deg,
                finished=result["finished"], elapsed_s=result["elapsed_game_s"],
                peak_fraction=min(1., result["max_progress_m"] / result["track_length_m"]),
                max_progress_m=result["max_progress_m"], result=f"{directory.name}/result.json")


def scores(rows):
    return dict(starts=len(rows), finishes=sum(r["finished"] for r in rows),
                mean_peak_fraction=mean(r["peak_fraction"] for r in rows))


def evaluate(folder, data_root, protocol, baseline, workers, device):
    training = read(folder / "training.json")
    for field in ("world_samples_by_drive", "inverse_samples_by_drive"):
        if training[field] != baseline[field]:
            raise ValueError(f"Sampling counts differ from the paired 96-pixel run in {field}")
    validation_losses = validate_selected(folder, data_root, device)
    directory = folder / "evaluation_checkpoints_10_58"
    directory.mkdir(exist_ok=True)
    checkpoint = folder / "policy.pt"
    reference = data_root / protocol["reference"]
    fixed = dict(track=protocol["track"], difficulty=protocol["difficulty"],
                 checkpoint_sha256=sha256(checkpoint), reference_sha256=sha256(reference / "data.npz"),
                 goal_mode="checkpoints", checkpoint_count=protocol["checkpoint_count"],
                 checkpoint_distances_m=protocol["checkpoint_distances_m"],
                 checkpoint_reference_indices=protocol["checkpoint_reference_indices"],
                 renderer_resolution=[196, 196], decision_hz=10, reference_lookahead_steps=None,
                 cpu_opponent=False, max_steps=1600, stall_steps=120)
    fresh, previous = protocol["fresh_starts"], protocol["previous_starts"]
    os.environ.update(OMP_WAIT_POLICY="PASSIVE", LIBGL_ALWAYS_SOFTWARE="1", LP_NUM_THREADS="1",
                      OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = []
        for seed, offset, yaw in [*fresh, *previous]:
            args = argparse.Namespace(data=data_root, checkpoint=checkpoint, reference=reference, device="cpu",
                                      cpu_opponent=False, race_seed=seed, track=protocol["track"],
                                      difficulty=protocol["difficulty"], seed=seed, start_offset_m=offset,
                                      start_yaw_deg=yaw, lookahead=None, max_steps=1600, stall_steps=120,
                                      cache_spatial=True, goal_mode="checkpoints", checkpoint_count=protocol["checkpoint_count"],
                                      out=directory / str(seed))
            expected = dict(fixed, seed=seed, start_offset_m=offset, start_yaw_deg=yaw)
            jobs.append(pool.submit(run_race, args, expected))
        rows = [job.result() for job in jobs]
    primary = rows[:len(fresh)]
    summary = dict(checkpoint_sha256=fixed["checkpoint_sha256"], new=scores(primary),
                   previous=scores(rows[len(fresh):]), combined=scores(rows), races=rows)
    write(directory / "summary.json", summary)
    reached = [sum(r["max_progress_m"] >= goal for r in primary) for goal in protocol["checkpoint_distances_m"][:-1]]
    reached.append(summary["new"]["finishes"])
    comparison = dict(selected_update=training["selected_inverse_update"], validation_losses=validation_losses,
                      standard=baseline["new"], high_resolution=summary["new"], reached=reached)
    write(folder / "comparison.json", comparison)
    return comparison
