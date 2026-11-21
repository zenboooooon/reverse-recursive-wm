"""Reproduce the native 196×196, width-512 Lighthouse reverse world model."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import redirect_stderr, redirect_stdout
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
CONFIGS = HERE / "configs"


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        json.dump(obj, out, indent=2, allow_nan=False)
        out.write("\n")
    Path(out.name).replace(path)


def teacher_key(track, episode):
    return f"{episode['split']}_{track}_s{episode['seed']}_d{episode['difficulty']}"


def check_receipt(path, track, episode):
    receipt = read(path)
    expected = dict(track=track, split=episode["split"], seed=episode["seed"], difficulty=episode["difficulty"],
                    start_offset_m=episode.get("start_offset_m", 0.), start_yaw_deg=episode.get("start_yaw_deg", 0.),
                    recovery_every=episode.get("recovery_every", 0), cpu_opponent=False, width=196, height=196,
                    race_seed=episode["seed"], complete=True)
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Unexpected teacher lap or incomplete receipt: {path}")


def collect_race(work, data, track, episode, game_python):
    # Stage all segments of one lap. Publish its completion receipt only after all segments exist.
    key = teacher_key(track, episode)
    receipt_path = Path("lap_receipts") / f"{key}.json"
    if (data / receipt_path).exists():
        check_receipt(data / receipt_path, track, episode)
        return
    with tempfile.TemporaryDirectory(dir=data, prefix=f".{key}-") as tmp:
        stage = Path(tmp)
        cmd = [game_python, HERE / "collect.py", "--out", stage, "--track", track, "--seeds", str(episode["seed"]),
               "--split", episode["split"], "--difficulty", str(episode["difficulty"]), "--width", "196",
               "--height", "196", "--start-offset-m", str(episode.get("start_offset_m", 0.)),
               "--start-yaw-deg", str(episode.get("start_yaw_deg", 0.)),
               "--recovery-every", str(episode.get("recovery_every", 0)), "--max-steps", str(episode.get("max_steps", 1600))]
        game_env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", LP_NUM_THREADS="1",
                        LIBGL_ALWAYS_SOFTWARE="1")
        with (work / f"collect_{key}.log").open("a") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, env=game_env)
        check_receipt(stage / receipt_path, track, episode)
        for segment in sorted(stage.glob(f"{key}*")):
            destination = data / segment.name
            if destination.exists():
                # A previous interrupted publication may already have placed this complete segment.
                # The prepare stage checks its trajectory against the fixed source manifest.
                if read(destination / "meta.json") != read(segment / "meta.json"):
                    raise ValueError(f"Conflicting existing segment {destination}")
            else:
                segment.rename(destination)
        (stage / receipt_path).replace(data / receipt_path)


def collect(work, data, recipe, game_python, workers):
    data.mkdir(parents=True, exist_ok=True)
    (data / "lap_receipts").mkdir(exist_ok=True)
    episodes = recipe["teacher_laps"]
    # Different output directories may deliberately share one collected data root.
    data_fd = os.open(data, os.O_DIRECTORY)
    try:
        fcntl.flock(data_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        missing = []
        for episode in episodes:
            receipt = data / "lap_receipts" / (teacher_key(recipe["track"], episode) + ".json")
            if receipt.exists():
                check_receipt(receipt, recipe["track"], episode)
            else:
                missing.append(episode)
        if missing:
            # Download shared assets with one game process before parallel collection.
            collect_race(work, data, recipe["track"], missing[0], game_python)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(collect_race, work, data, recipe["track"], ep, game_python) for ep in missing[1:]]
            for job in jobs:
                job.result()
    finally:
        os.close(data_fd)


def image_shape(archive, key):
    # Read only NumPy headers from compressed images; no RGBD frame bank is needed for preparation.
    from numpy.lib import format
    with archive.open(f"{key}.npy") as stream:
        version = format.read_magic(stream)
        if version == (1, 0):
            return format.read_array_header_1_0(stream)[0]
        if version == (2, 0):
            return format.read_array_header_2_0(stream)[0]
        raise ValueError(f"Unsupported NPY header version {version}")


def prepare(work, data, recipe):
    import numpy as np
    from play import sha256

    episodes = read(CONFIGS / "teacher_segments.json")
    for episode in recipe["teacher_laps"]:
        key = teacher_key(recipe["track"], episode)
        check_receipt(data / "lap_receipts" / f"{key}.json", recipe["track"], episode)
    archived = 0
    for rows in episodes.values():
        for row in rows:
            path = data / row["file"]
            meta = read(path.with_name("meta.json"))
            if any(meta[k] != row[k] for k in ("split", "track", "seed")):
                raise ValueError(f"Teacher metadata differs in {path}")
            steps = row["transitions"]
            with zipfile.ZipFile(path) as archive:
                if image_shape(archive, "rgb") != (steps+1, 196, 196, 3) or image_shape(archive, "depth") != (steps+1, 196, 196):
                    raise ValueError(f"RGBD shapes differ in {path}")
            with np.load(path, allow_pickle=False) as archive:
                fingerprint = hashlib.sha256(archive["tick_actions"].tobytes())
                fingerprint.update(archive["progress_m"].tobytes())
                if fingerprint.hexdigest() != row["trajectory_sha256"] or archive["actions"].shape != (steps, 7):
                    raise ValueError(f"Trajectory or action shape differs from the original run: {path}")
            row["sha256"] = sha256(path)
            archived += int(row["sha256"] == row.pop("archive_sha256"))
    manifest = recipe["source"]
    manifest["arguments"]["data"] = os.path.relpath(data, work)
    manifest["episodes"] = episodes
    source = work / "source.json"
    if source.exists() and read(source) != manifest:
        raise ValueError(f"A different dataset is already registered in {source}. Use a new work directory.")
    write(source, manifest)
    train_laps = sum(ep["split"] == "train" for ep in recipe["teacher_laps"])
    dev_laps = sum(ep["split"] == "dev" for ep in recipe["teacher_laps"])
    print(f"Verified {train_laps} training and {dev_laps} validation laps. "
          f"{archived}/{sum(map(len, episodes.values()))} segment archives match the original bytes.", flush=True)


def train(work, data, recipe, seed, device):
    from train_scratch_joint import fit
    fit(10, seed, 1., 1., source_path=work / "source.json", output_root=work, data_root=data,
        label_seeds=recipe["label_seeds"], device=device, action_microbatch=8, world_microbatch=8,
        resumable=True, cpu_frame_bank=True)


def require_training_device(device):
    if device == "cuda":
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Training requires a visible CUDA GPU with native bfloat16 support. "
                               "Select --device cpu for CPU execution.")


def game_environment(game_python):
    executable = shutil.which(str(game_python))
    if not executable:
        raise FileNotFoundError(f"Missing game Python {game_python}. Run scripts/setup.sh or set --game-python.")
    package_dir = subprocess.check_output([executable, "-c", "import sysconfig; print(sysconfig.get_path('platlib'))"],
                                          text=True).strip()
    os.environ["STK_GAME_SITE_PACKAGES"] = package_dir
    return executable


def train_and_validate(work, data, recipe, seed, device):
    from evaluate_196 import validate_selected

    with (work / f"train_{seed}.log").open("a", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        train(work, data, recipe, seed, device)
    folder = work / "labels_10" / f"seed_{seed}"
    with (work / f"validate_{seed}.log").open("a", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        print(validate_selected(folder, data, device), flush=True)


def evaluate_seed(work, data, seed, device, workers):
    from evaluate_196 import evaluate

    folder = work / "labels_10" / f"seed_{seed}"
    protocol = read(CONFIGS / "evaluation.json")
    baseline = read(CONFIGS / "baseline96.json")[str(seed)]
    with (work / f"evaluate_{seed}.log").open("a", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        result = evaluate(folder, data, protocol, baseline, workers, device)
        print(result, flush=True)
        return result


def comparison_totals(comparisons):
    totals = {}
    for key in ("standard", "high_resolution"):
        rows = [entry[key] for entry in comparisons.values()]
        totals[key] = dict(finishes=sum(row["finishes"] for row in rows), starts=sum(row["starts"] for row in rows),
                           mean_peak_fraction=mean(row["mean_peak_fraction"] for row in rows))
    return totals


def write_group_summary(work, reference_seeds, seeds, comparisons):
    totals = comparison_totals(comparisons)
    report = dict(per_seed=comparisons, totals=totals)
    ordered = sorted(seeds)
    if ordered == sorted(reference_seeds):
        path = work / "comparison.json"
    else:
        report["training_seeds"] = ordered
        group = "_".join(map(str, ordered))
        path = work / "groups" / f"seeds_{group}" / "summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
    write(path, report)
    print(f"Group summary: {path}", flush=True)
    print(json.dumps(totals, indent=2), flush=True)
    return path


def run_all(work, data, recipe, seeds, device, workers):
    # Spawn fresh processes so native game, Torch and thread settings stay local to each job.
    # Only validation uses the training device. The following evaluation reuses its cached loss.
    context = multiprocessing.get_context("spawn")
    options = dict(max_workers=1, mp_context=context, max_tasks_per_child=1)
    pending = {}
    comparisons = {}
    with ProcessPoolExecutor(**options) as trainers, ProcessPoolExecutor(**options) as evaluators:
        for seed in seeds:
            print(f"Training seed {seed}; updates: {work / f'train_{seed}.log'}", flush=True)
            training = trainers.submit(train_and_validate, work, data, recipe, seed, device)
            while True:
                done, _ = wait([training, *pending], return_when=FIRST_COMPLETED)
                for future in done.intersection(pending):
                    evaluated = pending.pop(future)
                    comparisons[evaluated] = future.result()
                    print(f"Completed 58 evaluation starts for seed {evaluated}", flush=True)
                if training in done:
                    training.result()
                    break
            print(f"Validated seed {seed}; queueing CPU evaluation: {work / f'evaluate_{seed}.log'}", flush=True)
            future = evaluators.submit(evaluate_seed, work, data, seed, device, workers)
            pending[future] = seed
        for future, seed in pending.items():
            comparisons[seed] = future.result()
            print(f"Completed 58 evaluation starts for seed {seed}", flush=True)
    write_group_summary(work, recipe["training_seeds"], seeds, comparisons)


def parse_args(recipe, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["collect", "prepare", "train", "validate", "evaluate", "all"])
    parser.add_argument("--work-dir", type=Path, default=HERE / "runs/solo196_width512")
    parser.add_argument("--data-dir", type=Path, help="Default: WORK_DIR/data")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--seed", type=int, choices=recipe["training_seeds"],
                           help="Defaults to all six seeds in all mode and seed 17 otherwise")
    selection.add_argument("--seeds", nargs="+", type=int, choices=recipe["training_seeds"],
                           help="Run a subset of the six original training seeds in all mode, in the supplied order")
    parser.add_argument("--device", choices=["cuda", "cpu"], help="Training/validation device; default comes from the recipe")
    bundled_game = HERE / ".game-env/bin/python"
    parser.add_argument("--game-python", default=os.environ.get("STK_GAME_PYTHON", str(bundled_game) if bundled_game.is_file() else sys.executable))
    parser.add_argument("--collect-workers", type=int, default=6)
    parser.add_argument("--eval-workers", type=int, default=8)
    args = parser.parse_args(argv)
    if args.seeds is not None:
        if args.mode != "all":
            parser.error("--seeds is supported in all mode; use --seed for a single stage")
        if len(set(args.seeds)) != len(args.seeds):
            parser.error("--seeds requires distinct training seeds")
        args.training_seeds = args.seeds
    elif args.seed is not None:
        args.training_seeds = [args.seed]
    else:
        args.training_seeds = recipe["training_seeds"] if args.mode == "all" else [17]
    if min(args.collect_workers, args.eval_workers) < 1:
        parser.error("Worker counts must be positive")
    return args


def main():
    recipe = read(CONFIGS / "experiment.json")
    args = parse_args(recipe)
    work = args.work_dir.resolve()
    source = work / "source.json"
    if args.data_dir:
        data = args.data_dir.resolve()
    elif source.is_file():
        data = (work / read(source)["arguments"]["data"]).resolve()
    else:
        data = work / "data"
    work.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("XDG_CACHE_HOME", os.environ.get("STK_CACHE_HOME", str(HERE / ".assets")))
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_WAIT_POLICY="PASSIVE")
    with (work / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another runner is using {work}")
        if args.mode in ("train", "all"):
            require_training_device(args.device or recipe["source"]["arguments"]["device"])
        if args.mode in ("collect", "evaluate", "all"):
            game_python = game_environment(args.game_python)
        if args.mode in ("collect", "all"):
            collect(work, data, recipe, game_python, args.collect_workers)
        if args.mode == "prepare" or (args.mode == "all" and not source.exists()):
            prepare(work, data, recipe)
        if args.mode in ("collect", "prepare"):
            return
        if not source.is_file():
            raise SystemExit(f"Missing {source}. Run collect and prepare first.")
        seed = args.training_seeds[0]
        if args.mode == "train":
            train(work, data, recipe, seed, args.device)
        elif args.mode == "validate":
            from evaluate_196 import validate_selected
            print(validate_selected(work / "labels_10" / f"seed_{seed}", data, args.device), flush=True)
        elif args.mode == "evaluate":
            print(evaluate_seed(work, data, seed, args.device, args.eval_workers), flush=True)
        else:
            run_all(work, data, recipe, args.training_seeds, args.device, args.eval_workers)


if __name__ == "__main__":
    main()
