"""Record one RGB/depth frame per decision and every intervening physics control."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
import tempfile

import numpy as np

from game import ACTION_FIELDS, KartGame, PHYSICS_HZ, TICKS_PER_DECISION


def collect(root, track, seed, difficulty, split, max_steps, width, height, start_offset_m,
            start_yaw_deg, recovery_every=0, cpu_opponent=False, race_seed=None):
    path = root / f"{split}_{track}_s{seed}_d{difficulty}"
    if path.exists() or (recovery_every and (root / f"{path.name}_seg00").exists()):
        raise FileExistsError(f"Episode already exists: {path}")
    race_seed = seed if race_seed is None else race_seed
    meta = dict(cpu_opponent=cpu_opponent, race_seed=race_seed, track=track, seed=seed, difficulty=difficulty, split=split, width=width,
                height=height, start_offset_m=start_offset_m, start_yaw_deg=start_yaw_deg)
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    with KartGame(track, race_seed, ai=True, cpu_opponent=cpu_opponent, difficulty=difficulty, width=width, height=height,
                  start_offset_m=start_offset_m, start_yaw_deg=start_yaw_deg) as game:
        observations = [game.observe()]
        controls = []
        segment = 0
        shift = yaw = 0.
        # Stagger interval boundaries so errors span curves as well as straights.
        next_disturbance = int(rng.integers(8, max(9, recovery_every + 1))) if recovery_every else None
        for i in range(1, max_steps + 1):
            observations.append(game.step())
            controls.append(game.last_tick_actions)
            finish = observations[-1]["finished"] or i == max_steps
            if finish or i == next_disturbance:
                episode_path = root / f"{path.name}_seg{segment:02d}" if recovery_every else path
                info = dict(meta, segment=segment, segment_start_offset_m=shift,
                            segment_start_yaw_deg=yaw, recovery_every=recovery_every,
                            track_length_m=game.length, start_progress_m=observations[0]["progress_m"])
                if not recovery_every or len(controls) >= 8:
                    save_episode(episode_path, observations, controls, info)
                if finish:
                    receipt = dict(meta, complete=bool(observations[-1]["finished"]),
                                   game_time_s=observations[-1]["game_time"],
                                   final_progress_m=observations[-1]["progress_m"],
                                   final_tick=observations[-1]["tick"], decisions=i,
                                   recovery_every=recovery_every)
                    receipts = root / "lap_receipts"
                    receipts.mkdir(exist_ok=True)
                    with tempfile.NamedTemporaryFile(mode="w", dir=receipts, delete=False) as file:
                        json.dump(receipt, file, indent=2)
                    Path(file.name).replace(receipts / f"{path.name}.json")
                    break
                shift = float(rng.choice([-1, 1]) * rng.uniform(.6, 2.5))
                yaw = float(rng.choice([-1, 1]) * rng.uniform(8, 35))
                observations = [game.displace(shift, yaw)]
                controls = []
                segment += 1
                next_disturbance += recovery_every


def save_episode(path, observations, controls, config, submitted_actions=None):
    lengths = [len(control) for control in controls]
    action_ticks = np.concatenate(controls)
    tick_offsets = np.asarray([0, *np.cumsum(lengths)], dtype=np.int32)
    arrays = {k: np.asarray([o[k] for o in observations]) for k in observations[0]
              if k != "track_length_m"}
    if not np.all(np.isfinite(arrays["depth"])) or np.max(arrays["rgb"]) == np.min(arrays["rgb"]):
        raise RuntimeError("Camera did not provide finite depth and nonconstant RGB")
    if not np.allclose(np.diff(arrays["game_time"]) * PHYSICS_HZ, lengths, rtol=0, atol=.01):
        raise RuntimeError("Expected one physics tick for each sampled action")
    arrays["depth"] = arrays["depth"].astype(np.float16)
    label = "first applied physics-tick control following this observation"
    if submitted_actions is not None:
        commands = np.asarray(submitted_actions, dtype=np.float32)
        if commands.shape != (len(controls), len(ACTION_FIELDS)):
            raise ValueError("Each observation needs one submitted action")
        arrays["engine_tick_actions"] = action_ticks
        action_ticks = np.repeat(commands, lengths, axis=0)
        label = "actual player command sent for each physics tick following the observation"
    arrays.update(actions=action_ticks[tick_offsets[:-1]], tick_actions=action_ticks,
                  tick_offsets=tick_offsets)
    meta = dict(config, physics_hz=PHYSICS_HZ,
                ticks_per_decision=TICKS_PER_DECISION, action_fields=ACTION_FIELDS,
                action_label=label,
                depth="pystk2 raw depth, float16", steps=len(controls), ticks=len(action_ticks),
                finished=observations[-1]["finished"], progress_m=observations[-1]["progress_m"],
                pystk2_version=version("pysupertuxkart2"))
    root = path.parent
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=".incomplete-") as directory:
        stage = Path(directory) / "episode"
        stage.mkdir()
        np.savez_compressed(stage / "data.npz", **arrays)
        (stage / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        stage.rename(path)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data")
    p.add_argument("--track", default="lighthouse")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--difficulty", type=int, choices=range(3), default=1)
    p.add_argument("--split", choices=["train", "dev", "test"], default="train")
    p.add_argument("--max-steps", type=int, default=1600)
    p.add_argument("--width", type=int, default=96)
    p.add_argument("--height", type=int, default=96)
    p.add_argument("--start-offset-m", type=float, default=0.)
    p.add_argument("--start-yaw-deg", type=float, default=0.)
    p.add_argument("--recovery-every", type=int, default=0, help="start a fresh displaced segment after this many decisions")
    args = p.parse_args()
    if min(args.max_steps, args.width, args.height) < 1:
        p.error("max steps and image dimensions must be positive")
    if args.recovery_every and (args.recovery_every < 10 or args.split != "train"):
        p.error("recovery recording requires training split and at least 10 decisions per interval")
    for seed in args.seeds:
        collect(args.out, args.track, seed, args.difficulty, args.split,
                args.max_steps, args.width, args.height, args.start_offset_m, args.start_yaw_deg,
                args.recovery_every)
