"""Drive one real race with a trained policy and record its decisions and RGB camera."""
import argparse
from collections import deque
import hashlib
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import secrets
import shutil
import site
import subprocess
import sys
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
CONTROL_NAMES = ("steer", "accel", "brake", "drift", "nitro", "fire", "rescue")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_reference(args):
    candidates = []
    for meta_path in sorted(args.data.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text())
        if meta["track"] != args.track or meta["split"] != "train":
            continue
        if int(meta["seed"]) == args.seed:
            raise ValueError(f"Evaluation seed {args.seed} was used to train on {args.track}")
        if not meta.get("finished") or meta.get("recovery_every", 0):
            continue
        if args.reference is None or meta_path.parent.resolve() == args.reference.resolve():
            candidates.append(meta_path.parent)
    if not candidates:
        raise ValueError("No completed, uninterrupted training lap matches this track and reference")
    folder = candidates[0]
    with np.load(folder / "data.npz", allow_pickle=False) as data:
        rgb, depth, progress = (data[k] for k in ("rgb", "depth", "progress_m"))
    if not len(rgb) == len(depth) == len(progress) or len(rgb) < 5 or not np.isfinite(progress).all():
        raise ValueError(f"Incomplete RGBD reference: {folder}")
    return folder, rgb, depth, progress


DEFAULT_CHECKPOINT_COUNT = 8


class CourseCheckpoints:
    """Hold a reference goal until the kart crosses its course-distance threshold."""
    def __init__(self, reference_envelope, lap_length, count=DEFAULT_CHECKPOINT_COUNT):
        if not 1 <= count <= len(reference_envelope):
            raise ValueError("Checkpoint count must be between one and the reference frame count")
        self.distances = lap_length * np.arange(1, count + 1) / count
        self.frames = np.minimum(np.searchsorted(reference_envelope, self.distances),
                                 len(reference_envelope) - 1)
        self.frames[-1] = len(reference_envelope) - 1
        if np.any(np.diff(self.frames) <= 0):
            raise ValueError("The reference lap must provide distinct frames for all requested checkpoints")
        self.index = 0

    def target(self, progress):
        while self.index < len(self.frames) - 1 and progress >= self.distances[self.index]:
            self.index += 1
        return int(self.frames[self.index])


def get_ffmpeg():
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError("Install ffmpeg or imageio-ffmpeg to record the game") from None


def play(args, folder, recorder=None):
    py_version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    game_lib = Path(os.environ.get("STK_GAME_SITE_PACKAGES", HERE / ".game-env" / "lib" / py_version / "site-packages"))
    if game_lib.is_dir():
        site.addsitedir(str(game_lib))
    import torch
    from game import KartGame
    from train import STKPolicy

    ref_folder, rgb, depth, ref_progress = load_reference(args)
    # A cumulative envelope gives a unique first passage time even when the teacher reverses.
    envelope = np.maximum.accumulate(ref_progress)
    height, width = rgb.shape[1:3]
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    checkpoint_bytes = args.checkpoint.read_bytes()
    checkpoint_hash = hashlib.sha256(checkpoint_bytes).hexdigest()
    policy = STKPolicy.load(io.BytesIO(checkpoint_bytes), device=args.device)
    mode = getattr(args, "goal_mode", None) or (
        "lookahead" if args.lookahead is not None or recorder is not None else "checkpoints")
    lookahead = args.lookahead if args.lookahead is not None else policy.lookahead
    del checkpoint_bytes
    cached = None
    if getattr(args, "cache_spatial", False):
        from cached_policy import CachedRacePolicy
        cached = CachedRacePolicy(policy, rgb, depth)
    ffmpeg = get_ffmpeg()
    fps = 10
    encode = [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
              "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-framerate", str(fps),
              "-i", "pipe:0", "-an", "-vf", "scale=384:-2:flags=neighbor", "-threads", "1",
              "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
              str(folder / "gameplay.mp4")]
    actions, on_road = [], []
    best = 0.
    last_advance_distance = 0.
    last_advance = 0
    finish_reason = "step_limit"
    start = dict(start_offset_m=args.start_offset_m, start_yaw_deg=args.start_yaw_deg)
    roll_in = recorder.start_pose(args, width, height) if recorder is not None else None
    race_seed = getattr(args, "race_seed", args.seed)
    with KartGame(track=args.track, seed=race_seed, ai=False, width=width, height=height,
                  difficulty=args.difficulty, cpu_opponent=getattr(args, "cpu_opponent", False), **start) as game, (
            folder / "decisions.jsonl").open("w") as trace:
        obs = recorder.restore(game, roll_in) if roll_in is not None else game.observe()
        best = last_advance_distance = float(obs["progress_m"])
        start_progress = best
        if recorder is not None:
            recorder.begin(game, obs)
        start_time = float(obs["game_time"])
        lap_length = float(obs["track_length_m"])
        if not np.isfinite(lap_length) or lap_length <= 0:
            raise ValueError("Game did not supply a valid track length")
        checkpoints = CourseCheckpoints(envelope, lap_length, getattr(args, "checkpoint_count", DEFAULT_CHECKPOINT_COUNT)) if mode == "checkpoints" else None
        current_rgb, current_depth = deque(maxlen=4), deque(maxlen=4)
        with subprocess.Popen(encode, stdin=subprocess.PIPE) as video:
            try:
                video.stdin.write(np.ascontiguousarray(obs["rgb"]).tobytes())
                for i in range(1, args.max_steps + 1):
                    progress = float(obs["progress_m"])
                    if checkpoints is not None:
                        goal_index = checkpoints.target(progress)
                    else:
                        teacher_index = int(np.searchsorted(envelope, progress, side="left"))
                        goal_index = min(teacher_index + lookahead, len(rgb) - 1)
                    segment = slice(max(0, goal_index - 3), goal_index + 1)
                    if cached is not None:
                        action = cached.act(obs["rgb"], obs["depth"], goal_index)
                    else:
                        current_rgb.append(np.asarray(obs["rgb"]).copy())
                        current_depth.append(np.asarray(obs["depth"]).copy())
                        action = np.asarray(policy.act(np.stack(current_rgb), np.stack(current_depth),
                                                       rgb[segment], depth[segment]), dtype=np.float32)
                    if action.shape != (7,) or not np.isfinite(action).all():
                        raise ValueError(f"Invalid policy output: {action}")
                    obs = game.step(action)
                    if recorder is not None:
                        recorder.add(game, obs, action, goal_index)
                    video.stdin.write(np.ascontiguousarray(obs["rgb"]).tobytes())
                    progress_after = float(obs["progress_m"])
                    trace.write(json.dumps(dict(step=i, progress_before_m=progress, goal_reference_index=goal_index,
                                                goal_progress_m=float(ref_progress[goal_index]),
                                                goal_checkpoint=checkpoints.index + 1 if checkpoints else None,
                                                action=action.tolist(), progress_after_m=progress_after,
                                                speed_mps=float(obs["speed_mps"]), on_road=bool(obs["on_road"]),
                                                game_time=float(obs["game_time"]), finished=bool(obs["finished"])),
                                           allow_nan=False) + "\n")
                    actions.append(action)
                    on_road.append(bool(obs["on_road"]))
                    best = max(best, progress_after)
                    if best > last_advance_distance + .2:
                        last_advance = i
                        last_advance_distance = best
                    if bool(obs["finished"]):
                        finish_reason = "lap_completed"
                        break
                    if i - last_advance >= args.stall_steps:
                        finish_reason = "no_forward_progress"
                        break
            finally:
                video.stdin.close()
        if video.returncode:
            raise RuntimeError(f"Video encoder returned {video.returncode}")
    action_matrix = np.stack(actions)
    travelled = float(obs["progress_m"])
    metrics = dict(track=args.track, seed=args.seed, difficulty=args.difficulty, start_offset_m=args.start_offset_m,
                start_yaw_deg=args.start_yaw_deg,
                cpu_opponent=getattr(args, "cpu_opponent", False),
                pystk2_version=version("pysupertuxkart2"), renderer_resolution=[width, height],
                max_steps=args.max_steps, stall_steps=args.stall_steps, start_progress_m=start_progress,
                checkpoint=os.path.relpath(args.checkpoint.resolve(), args.out), checkpoint_sha256=checkpoint_hash,
                reference=os.path.relpath(ref_folder.resolve(), args.out), reference_sha256=sha256(ref_folder / "data.npz"),
                goal_mode=mode, goal_selection="current game progress locates a separate training reference by distance; "
                               "select a goal history ending N reference decisions ahead",
                reference_lookahead_steps=lookahead if mode == "lookahead" else None, lookahead_history_frames=4,
                controller="PLAYER_CONTROL / learned policy at every decision",
                decision_hz=fps, steps=len(actions), finished=bool(obs["finished"]),
                termination=finish_reason, track_length_m=lap_length, final_progress_m=travelled,
                max_progress_m=best, progress_fraction=travelled / lap_length,
                elapsed_game_s=float(obs["game_time"]) - start_time, fraction_on_road=float(np.mean(on_road)),
                action_names=list(CONTROL_NAMES), action_mean=action_matrix.mean(axis=0).tolist(),
                action_min=action_matrix.min(axis=0).tolist(), action_max=action_matrix.max(axis=0).tolist(),
                video="gameplay.mp4", decisions="decisions.jsonl")
    if checkpoints is not None:
        metrics.update(goal_selection="sequential equal-distance reference goals",
                       checkpoint_count=len(checkpoints.frames),
                       checkpoint_distances_m=checkpoints.distances.tolist(),
                       checkpoint_reference_indices=checkpoints.frames.tolist())
    if getattr(args, "cpu_opponent", False):
        metrics.update(race_seed=race_seed, position=obs["position"], opponent_progress_m=obs["opponent_progress_m"],
                       opponent_finished=obs["opponent_finished"], finished=obs["player_finished"],
                       won_duel=bool(obs["player_finished"] and obs["position"] == 1))
    if recorder is not None:
        recorder.save(folder, metrics)
    return metrics


def main(recorder=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Optional training episode directory from --data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--random-race-seed", action="store_true", help="Draw a fresh race seed and record it in result.json")
    parser.add_argument("--cpu-opponent", action="store_true", help="Race against one native AI kart")
    parser.add_argument("--track", default="lighthouse")
    parser.add_argument("--seed", type=int, required=recorder is not None, default=9715)
    parser.add_argument("--difficulty", type=int, default=1)
    parser.add_argument("--start-offset-m", type=float, default=0. if recorder is not None else .6,
                        help="Initial lateral offset from the grid slot in metres")
    parser.add_argument("--start-yaw-deg", type=float, default=0. if recorder is not None else 7.,
                        help="Initial yaw perturbation about the kart's up axis")
    parser.add_argument("--goal-mode", choices=("checkpoints", "lookahead"),
                        help="Default solo play uses eight sequential reference goals")
    parser.add_argument("--checkpoint-count", type=int, default=DEFAULT_CHECKPOINT_COUNT,
                        help="Number of equal-distance goals, including the finish (default: 8)")
    parser.add_argument("--lookahead", type=int, help="Defaults to the horizon stored in the checkpoint")
    parser.add_argument("--max-steps", type=int, default=1600)
    parser.add_argument("--stall-steps", type=int, default=120)
    parser.add_argument("--device", default="cpu")
    if recorder is not None:
        parser.add_argument("--roll-in-m", type=float, default=0.,
                            help="Initialize this training run at an AI pose near this course distance")
    args = parser.parse_args()
    if args.goal_mode == "checkpoints" and args.lookahead is not None:
        parser.error("--lookahead applies only to the lookahead goal mode")
    if args.random_race_seed:
        args.seed = secrets.randbelow(2**30) + 2**30
    if min(args.lookahead if args.lookahead is not None else 1, args.max_steps, args.stall_steps) < 1:
        parser.error("Lookahead, stall and step budgets must be positive")
    if args.out.exists():
        parser.error("Output directory already exists. Use a new --out for each run.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=args.out.name + "-", dir=args.out.parent) as tmp:
        folder = Path(tmp) / "race"
        folder.mkdir()
        metrics = play(args, folder, recorder)
        (folder / "result.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
        folder.rename(args.out)
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
