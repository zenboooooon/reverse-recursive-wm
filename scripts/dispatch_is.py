#!/usr/bin/env python3
"""Dispatch unclaimed legacy Lighthouse seeds to one Slurm GPU and evaluate returned policies locally."""
import argparse
import fcntl
import hashlib
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from merge_seed_results import merge
from run_196x512 import CONFIGS, read, write

SEEDS = read(CONFIGS / "experiment.json")["training_seeds"]
OWNER = "is-slurm"
FILES = ("policy.pt", "config.json", "training.json", "selected_validation.json")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
       "-o", "ServerAliveCountMax=3"]
q = shlex.quote


class Retry(Exception):
    """No mutation may be replayed just because the connection failed."""


def ssh(host, command, query=True):
    try:
        result = subprocess.run([*SSH, host, command], capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired as exc:
        raise Retry("SSH timed out") from exc
    if result.returncode:
        message = (result.stderr or result.stdout).strip()
        if result.returncode == 255 or query:
            raise Retry(f"Remote command unavailable ({result.returncode}): {message}")
        raise RuntimeError(f"Remote command failed ({result.returncode}): {message}")
    return result.stdout.strip()


def verified_id(value):
    if not re.fullmatch(r"[1-9][0-9]*", value):
        raise ValueError(f"Invalid Slurm job receipt {value!r}")
    return value


def save_ack(path, job):
    verified_id(job)
    with tempfile.NamedTemporaryFile("w", dir=path.parent) as tmp:
        tmp.write(job + "\n")
        tmp.flush()
        os.fsync(tmp.fileno())
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            if path.read_text().strip() != job:
                raise ValueError(f"Conflicting job receipt in {path}")


def queue(a, seed):
    command = shlex.join(["squeue", "--me", "-h", "--name", f"stk196-seed{seed}", "-o", "%i|%j|%Z|%T"])
    rows = [line.strip().split("|") for line in ssh(a.host, command).splitlines()]
    return {verified_id(row[0]): row[3] for row in rows if len(row) == 4 and
            row[1] == f"stk196-seed{seed}" and row[2] == str(a.remote_dir)}


def job_id(a, seed):
    receipt = a.state / f"seed_{seed}.job"
    remote = q(str(a.remote_work / f"dispatch/seed_{seed}.job"))
    local = verified_id(receipt.read_text().strip()) if receipt.exists() else None
    recorded = ssh(a.host, f"if test -e {remote}; then cat {remote}; fi")
    if recorded:
        save_ack(receipt, recorded)
        return recorded
    if local:
        return local
    jobs = queue(a, seed)
    if len(jobs) == 1:
        job = next(iter(jobs))
        save_ack(receipt, job)
        return job
    if jobs:
        raise RuntimeError(f"Multiple possible jobs for seed {seed}: {jobs}")
    ready = a.state / f"seed_{seed}.ready"
    attempted = a.state / f"seed_{seed}.attempted"
    if not ready.exists() or attempted.exists():
        # A lost sbatch response can precede squeue visibility. Never submit a second job.
        marker = a.state / f"seed_{seed}.uncertain"
        if not marker.exists():
            marker.touch(exist_ok=False)
        if time.time() - marker.stat().st_mtime < 180:
            raise Retry(f"Waiting for a job receipt or queue entry for reserved seed {seed}")
        raise RuntimeError(f"Reserved seed {seed} has no verifiable job ID. Reconcile Slurm accounting and {receipt} before restarting.")
    attempted.touch(exist_ok=False)
    cmd = shlex.join(["sbatch", "--parsable", "-p", a.partition, f"--gres={a.gres}", f"--qos={a.qos}",
                      f"--job-name=stk196-seed{seed}", "scripts/is-train.sbatch", str(seed)])
    # Publish the remote receipt even if the SSH connection drops after sbatch returns.
    command = (f"set -eu; cd {q(str(a.remote_dir))}; mkdir -p {q(str(a.remote_work / 'dispatch'))}; "
               f"if test -s {remote}; then cat {remote}; else j=$({cmd}); j=${{j%%;*}}; "
               f"case $j in ''|*[!0-9]*) exit 2;; esac; t=$(mktemp {remote}.XXXXXX); "
               f"printf '%s\n' \"$j\" >\"$t\"; ln \"$t\" {remote}; rm -f \"$t\"; cat {remote}; fi")
    job = verified_id(ssh(a.host, command, query=False))
    save_ack(receipt, job)
    print(f"Submitted seed {seed} as Slurm job {job}", flush=True)
    return job


def completed(a, seed, job):
    missing = a.state / f"seed_{seed}.accounting"
    if job in queue(a, seed):
        if missing.exists():
            missing.unlink()
        return False
    rows = ssh(a.host, shlex.join(["sacct", "-X", "-n", "-P", "-j", job,
                                   "-o", "JobIDRaw,JobName%64,WorkDir%512,State,ExitCode"])).splitlines()
    for line in rows:
        vals = line.rstrip("|").split("|")
        if not vals or vals[0] != job:
            continue
        if len(vals) != 5 or vals[1:3] != [f"stk196-seed{seed}", str(a.remote_dir)]:
            raise ValueError(f"Slurm job {job} does not match the reserved seed and working directory: {line}")
        state, code = vals[3:]
        if state == "COMPLETED" and code == "0:0":
            return True
        if state in ("PENDING", "RUNNING", "REQUEUED", "REQUEUE_HOLD", "COMPLETING", "SUSPENDED", "CONFIGURING"):
            return False
        if state == "PREEMPTED":
            if not missing.exists():
                missing.touch()
            if time.time() - missing.stat().st_mtime <= 600:
                raise Retry(f"Waiting for Slurm requeue after preemption of job {job}")
        raise RuntimeError(f"Slurm job {job}, seed {seed}: {state} ({code}). See its remote Slurm log.")
    if not missing.exists():
        missing.touch()
    if time.time() - missing.stat().st_mtime > 900:
        raise RuntimeError(f"Job {job} is absent from both squeue and sacct; check the allocation before restarting")
    raise Retry(f"Waiting for accounting for job {job} (seed {seed})")


def check_policy(folder, seed):
    cfg, history, selected = [read(folder / f) for f in FILES[1:]]
    with (folder / "policy.pt").open("rb") as checkpoint:
        digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    best = min(history["inverse_dev"], key=lambda row: row["loss"])
    action = selected["losses"]["action"]
    if (not math.isfinite(action) or not math.isfinite(best["loss"]) or cfg["arguments"]["seed"] != seed
            or cfg["arguments"]["device"] != "cuda" or selected.get("device") != "cuda"
            or selected["checkpoint_sha256"] != digest or selected["update"] != best["step"]
            or history["selected_inverse_update"] != best["step"] or abs(action - best["loss"]) >= 1e-5):
        raise ValueError(f"Returned training, selected policy or GPU validation is inconsistent for seed {seed}")
    return digest, best["step"]


def import_result(a, seed, job):
    target = a.root / f"labels_10/seed_{seed}"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=f".is-seed{seed}-") as tmp:
        stage = Path(tmp) / target.name
        stage.mkdir()
        src = f"{a.host}:{a.remote_work}/labels_10/seed_{seed}/"
        cmd = ["rsync", "-as", "--timeout=180", "-e", shlex.join(SSH), "--files-from=-", src, str(stage) + "/"]
        result = subprocess.run(cmd, input="\n".join(FILES) + "\n", text=True)
        if result.returncode in (10, 12, 30, 35, 255):
            raise Retry(f"rsync connection interrupted ({result.returncode})")
        result.check_returncode()
        digest, step = check_policy(stage, seed)
        subprocess.run([a.train_python, "-c", "import sys,torch; x=torch.load(sys.argv[1],map_location='cpu',"
                        "weights_only=True,mmap=True); assert x['inverse_update']==int(sys.argv[2])",
                        stage / "policy.pt", str(step)], check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        write(stage / "is-import.json", dict(seed=seed, owner=OWNER, job_id=job, checkpoint_sha256=digest, update=step))
        if target.exists():
            raise FileExistsError(f"Refusing to replace {target}; check its source before importing")
        stage.rename(target)
    print(f"Imported seed {seed} from Slurm job {job} at update {step}", flush=True)


def start_evaluation(a, seed):
    folder = a.root / f"labels_10/seed_{seed}"
    receipt = read(folder / "is-import.json")
    if (receipt["seed"] != seed or receipt["owner"] != OWNER
            or receipt["job_id"] != verified_id((a.state / f"seed_{seed}.job").read_text().strip())
            or check_policy(folder, seed) != (receipt["checkpoint_sha256"], receipt["update"])):
        raise ValueError(f"Invalid imported seed {seed}")
    with (a.state / "evaluation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        cmd = ["nice", "-n", "15", a.train_python, "-u", REPO / "run_196x512.py", "evaluate", "--seed", str(seed),
               "--device", "cuda", "--data-dir", a.root / "data", "--work-dir", a.root,
               "--game-python", a.legacy_dir / ".game-env/bin/python", "--eval-workers", "1"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", XDG_CACHE_HOME=str(a.legacy_dir / ".assets"),
                   PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1")
        with (a.state / f"evaluate_{seed}.log").open("a") as log:
            print(f"Evaluating seed {seed} on the source CPU", flush=True)
            return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, pass_fds=(lock.fileno(),))


def claim_next(a):
    for seed in reversed(SEEDS):
        if ((a.root / f"dispatch/seed_{seed}.json").exists() or (a.root / f"train_{seed}.log").exists() or
                (a.root / f"labels_10/seed_{seed}").exists()):
            continue
        result = subprocess.run([sys.executable, a.legacy_dir / "run_196x512.py", "claim-remote",
                                 "--owner", OWNER, "--seed", str(seed)], cwd=a.legacy_dir)
        if result.returncode == 0:
            (a.state / f"seed_{seed}.ready").touch(exist_ok=False)
            return True
        if result.returncode != 3:
            raise RuntimeError(f"Source claim command failed for seed {seed}: {result.returncode}")
    return False


def dispatch(a):
    worker = None
    tracked = None
    while True:
        try:
            if worker and worker.poll() is not None:
                if worker.returncode:
                    raise RuntimeError(f"Local policy evaluation failed ({worker.returncode}); see {a.state}/evaluate_*.log")
                worker = None
            results = [a.root / f"labels_10/seed_{s}/comparison.json" for s in SEEDS]
            if all(path.is_file() for path in results):
                merge(results, a.root / "comparison.json")
                print("Merged all six paired seeds", flush=True)
                return
            active = []
            for seed in reversed(SEEDS):
                lease = a.root / f"dispatch/seed_{seed}.json"
                if not lease.is_file() or read(lease).get("owner") != OWNER:
                    continue
                folder = a.root / f"labels_10/seed_{seed}"
                if not (folder / "is-import.json").is_file():
                    if folder.exists():
                        raise FileExistsError(f"Existing {folder} has no import receipt")
                    active.append(seed)
                elif not worker and not (folder / "comparison.json").is_file():
                    worker = start_evaluation(a, seed)
            if len(active) > 1:
                raise RuntimeError(f"Multiple unimported remote claims: {active}. Reconcile their receipts.")
            if active:
                seed = active[0]
                job = job_id(a, seed)
                if tracked != job:
                    print(f"Monitoring Slurm job {job} for seed {seed}", flush=True)
                    tracked = job
                if completed(a, seed, job):
                    import_result(a, seed, job)
                    continue
            elif claim_next(a):
                continue
        except Retry as exc:
            print(exc, flush=True)
        time.sleep(a.poll_seconds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy-dir", required=True, type=Path)
    p.add_argument("--train-python", required=True, type=Path)
    p.add_argument("--remote-dir", required=True, type=Path)
    p.add_argument("--host", default="stk-worker")
    p.add_argument("--poll-seconds", type=int, default=60)
    p.add_argument("--partition", default="a100_3g")
    p.add_argument("--gres", default="gpu:3g.40gb:1")
    p.add_argument("--qos", default="low")
    a = p.parse_args()
    if not a.remote_dir.is_absolute() or a.poll_seconds < 1 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", a.host):
        p.error("Supply an absolute remote directory, a positive poll interval and a valid SSH alias")
    a.legacy_dir = a.legacy_dir.resolve()
    a.train_python = a.train_python.absolute()  # Preserve the virtualenv path rather than resolving the symlink.
    a.remote_work = a.remote_dir / "runs/solo196_width512"
    a.root = a.legacy_dir / "runs/solo196_width512"
    a.state = a.root / "dispatch" / OWNER
    a.state.mkdir(parents=True, exist_ok=True)
    with (a.state / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dispatch(a)


if __name__ == "__main__":
    main()
