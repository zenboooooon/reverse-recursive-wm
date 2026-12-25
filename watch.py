"""Inspect current progress, or supervise the trainer within a scheduler allocation."""

import json
import subprocess
import sys
import time
from pathlib import Path

D = Path("runs/axes_tps_a256")
ROOT = D / "a64"


def status():
    print(time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    for key in ("max", "extra", "forks", "ready", "a64/progress", "a64/done"):
        p = D / (key + ".json")
        if p.exists():
            print(key, json.loads(p.read_text()))
    ck = ROOT / "resume.pt"
    if ck.exists():
        print("Checkpoint", time.ctime(ck.stat().st_mtime))
        if time.time() - ck.stat().st_mtime > 1800 and not (ROOT / "done.json").exists():
            print(
                "No checkpoint for 30 minutes. Inspect validation, logs and GPU usage before intervening."
            )
    if (D / "stop").exists():
        print("Stop requested.")
    if (D / "train.log").exists():
        subprocess.run(["tail", "-n", "4", str(D / "train.log")])


def foreground():
    if (D / "stop").exists():
        (D / "stop").rename(D / f"stopped-{time.time_ns()}")
    previous = None
    with (D / "watch.log").open("a") as audit, (D / "train.log").open("a") as log:
        while not (ROOT / "done.json").exists() and not (D / "stop").exists():
            with subprocess.Popen(
                [sys.executable, "-u", "train.py"], stdout=log, stderr=subprocess.STDOUT
            ) as p:
                print("Trainer PID", p.pid, "Output", log.name)
                while True:
                    print(
                        "PID", p.pid, "next check", time.ctime(time.time() + 900), file=audit, flush=True
                    )
                    subprocess.run(
                        [sys.executable, "-u", __file__, "status"],
                        stdout=audit,
                        stderr=subprocess.STDOUT,
                    )
                    try:
                        code = p.wait(timeout=900)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                print(time.ctime(), "exit", code, file=audit, flush=True)
            if code == 0 or (D / "stop").exists():
                return
            ck = ROOT / "resume.pt"
            key = ck.stat().st_mtime_ns if ck.exists() else 0
            if key == previous:
                raise SystemExit("Repeated failure. See " + log.name)
            previous = key
            time.sleep(60)


if __name__ == "__main__":
    {"status": status, "foreground": foreground}[sys.argv[1]]()
