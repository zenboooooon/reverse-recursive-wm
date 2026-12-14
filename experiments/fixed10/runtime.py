import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PYTHON = Path(sys.executable)
gpu_env = os.environ.copy

def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(value if isinstance(value, str) else json.dumps(value, indent=2) + '\n')
    os.replace(tmp, path)


@contextmanager
def exclusive(path, *, wait=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield


def ctl(*args):
    return subprocess.check_output(['systemctl', '--user', *args], text=True, timeout=90).strip()


def unit_state(name):
    return dict(row.split('=', 1) for row in ctl('show', name, '-p',
                'LoadState,ActiveState,Result,ExecMainStatus,ExecMainExitTimestamp,MainPID').splitlines())


def read_tail(path, size=5000):
    if not path.is_file():
        return ''
    with path.open('rb') as file:
        file.seek(max(0, path.stat().st_size-size))
        return file.read().decode(errors='replace')

def systemd_arg(arg):
    arg = str(arg)
    if any(ord(c) < 32 for c in arg):
        raise ValueError("Control characters are unsupported in unit arguments")
    return '"' + arg.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("$", "$$") + '"'


def gpu_wait(config):
    # The training process interprets CUDA indices relative to CUDA_VISIBLE_DEVICES.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--device", default="cuda")
    device = parser.parse_known_args(config["args"])[0].device
    if not device.startswith("cuda"):
        return None
    index = int(device.partition(":")[2] or 0)
    env = dict(os.environ, **config["env"])
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and index >= len(visible.split(",")):
        return f"CUDA device {device} outside CUDA_VISIBLE_DEVICES"
    gpu = visible.split(",")[index] if visible is not None else str(index)
    try:
        if required := config.get("min_free_mib"):
            free = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=memory.free",
                                            "--format=csv,noheader,nounits"], env=env, text=True, timeout=20)
            if int(free.strip()) < required:
                return f"waiting for {required} MiB on GPU {gpu} ({free.strip()} MiB available)"
            return None
        result = subprocess.run(["nvidia-smi", "-i", gpu, "--query-compute-apps=pid",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                env=env, timeout=20)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return f"GPU inventory unavailable: {error}"
    if result.returncode:
        return f"GPU inventory unavailable: {result.stderr.strip()}"
    if result.stdout.strip():
        return f"waiting for GPU {gpu}, active compute PIDs {result.stdout.split()}"
    return None

def check(out, worker, timer):
    with exclusive(out / "watch.lock", wait=True):
        now = time.time()
        previous = read(out / "watch.json")
        phase = read(out / "phase.json").get("phase", "cache")
        step = read(out / "progress.json").get("step", 0)
        log = out / "worker.log"
        checkpoint = out / "resume.pt"
        unit = unit_state(worker)
        active = unit["ActiveState"] in ("activating", "active", "reloading")
        marker = [phase, step, log.stat().st_size if log.exists() else 0,
                  checkpoint.stat().st_mtime if checkpoint.exists() else None]
        last_move = previous.get("last_move", now) if marker == previous.get("marker") else now
        # Key retries on scientific progress. A repeated traceback also appends to the log.
        attempts = previous.get("attempts", 0) if [phase, step] == previous.get("position") else 0
        state = {"time": now, "next": (int(now // 900) + 1) * 900, "position": [phase, step],
                 "marker": marker, "last_move": last_move, "unit": unit, "log_tail": read_tail(log, 1800)}
        if (out / "done.json").is_file():
            state.update(action="complete", next=None)
            ctl("disable", "--now", timer)
        elif (out / "paused").exists() or unit["ActiveState"] == "deactivating":
            state["action"] = "stopped or stopping"
        elif active and now - last_move < 3600:
            state["action"] = "running"
        elif unit["ActiveState"] == "inactive" and unit.get("ExecMainStatus") == "15":
            write(out / "paused", "Worker stopped. Resume with fixed10_watch.py resume.\n")
            state["action"] = "paused"
        elif attempts >= 3:
            state["action"] = "inspect repeated failure"
        else:
            if active or unit["ActiveState"] == "failed":
                write(out / f"failure-{phase}-{step}-{int(now)}.json", state)
            waiting = None if phase == "evaluation" else gpu_wait({
                "args": ["--device", "cuda:0"], "env": gpu_env(), "min_free_mib": 5200})
            if waiting:
                state["action"] = waiting
            else:
                ctl("restart" if active else "start", "--no-block", worker)
                state["action"] = "recovering" if active or step or attempts else "starting"
                attempts += 1
                state["last_move"] = now
        write(out / "watch.json", dict(state, attempts=attempts))
        print(state["action"], phase, step)
