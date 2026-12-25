"""Rebuild tic commands from the pinned public DSDA demo archive members."""

import argparse
import hashlib
import json
import shutil
import time
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from axes_tps_render import ROOT, UV, B, write
from commands import commands, index, valid
from decode import decode_lmp
from render_dsda_human_multimap import ASSETS, LEGACY, digest


def fetch(demo, cache):
    target = ROOT / demo["archive"]
    target.parent.mkdir(exist_ok=True, parents=True)
    if not target.exists():
        tmp = target.with_suffix(".partial")
        local = cache / demo["archive"] if cache else None
        if local and local.is_file():
            shutil.copyfile(local, tmp)
        else:
            url = demo.get("download_url", demo["file"])
            req = urllib.request.Request(
                url, headers={"User-Agent": "DoomHumanReplayDataset/1.0 (academic gameplay research)"}
            )
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(req, timeout=60) as src, tmp.open("wb") as f:
                        shutil.copyfileobj(src, f)
                    break
                except OSError:
                    if attempt == 4:
                        raise
                    time.sleep(2**attempt)
        with ZipFile(tmp) as z:
            if hashlib.sha256(z.read(demo["member"])).hexdigest() != demo["demo_sha256"]:
                raise ValueError(f"Wrong recording in {tmp}")
        tmp.replace(target)
    with ZipFile(target) as z:
        raw = z.read(demo["member"])
    if hashlib.sha256(raw).hexdigest() != demo["demo_sha256"]:
        raise ValueError(f"Recording changed in {target}")
    meta, arrays = decode_lmp(raw)
    if any(meta[k] != demo[k] for k in meta):
        raise ValueError(f"Header mismatch in {target}")
    dest = ROOT / demo["commands"]
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(dest)


def lines(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def layout():
    for folder in (B, UV, ROOT, LEGACY):
        folder.mkdir(parents=True, exist_ok=True)
    demos = index("commands")
    records = index("segments")
    assert len(demos) == 1890 and len(records) == 3040
    keys = {d["demo_sha256"]: d for d in demos}
    assert set(keys) == {r["demo_sha256"] for r in records}
    for r in records:
        d = keys[r["demo_sha256"]]
        assert r["source"] == d["source"] == "human-play"
        assert (
            r["session"] == d["recording_sha256"]
            and Path(r["native_path"]).resolve() == ROOT / d["commands"]
        )
    held = [r for r in records if r["category"] == "UV Max" and r["split"] != "train"]
    held_sessions = {r["session"] for r in held}
    held_demos = {r["demo_sha256"] for r in held}
    train = [
        r for r in records if r["session"] not in held_sessions and r["demo_sha256"] not in held_demos
    ]
    assert (
        len(held) == 129 and len(train) == 2911 and sum(r["category"] == "UV Max" for r in train) == 658
    )
    lines(UV / "train.jsonl", train)
    lines(UV / "episodes.jsonl", records)
    lines(ROOT / "commands.jsonl", demos)
    lines(LEGACY / "videos.jsonl", index("legacy"))
    return demos, train


def windows(train):
    # Same length-proportional allocation and ordering as the FPS baseline.
    rng = np.random.default_rng(17)
    starts = [valid(commands(r)[1], 20) for r in train]
    counts = np.array(list(map(len, starts)))
    size = 20000 * 32
    alloc = size * counts / counts.sum()
    num = alloc.astype(int)
    num[np.argsort(num - alloc)[: size - num.sum()]] += 1
    assert min(num) > 0
    plan = np.concatenate(
        [
            np.column_stack((np.full(k, i), rng.choice(t, k, replace=False)))
            for i, (t, k) in enumerate(zip(starts, num))
        ]
    ).astype(np.int32)
    rng.shuffle(plan)
    assert plan.shape == (size, 2)
    np.save(B / "schedule.npy", plan)
    sha = digest(B / "schedule.npy")
    assert sha == "0b7d8d0fe8b24d45e4e2dbdc240554c9bd94a97865276a8fdc626c6cfa9995cd", sha
    write(B / "windows.json", dict(train=len(train), windows=size, plan_sha256=sha))
    print("Verified 2,911 segments, 640,000 windows", sha, flush=True)


def assets():
    for filename, sha in [
        ("doom1.wad", "1d7d43be501e67d927e415e0b8f3e29c3bf33075e859721816f652a526cac771"),
        ("E1M1.wad", "2ee20cc35794d6a26995d70e001a856387b570c49e79d8e28a08235a22728aee"),
    ]:
        if digest(ASSETS / filename) != sha:
            raise ValueError("Wrong " + filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Optional root containing archives/doom/")
    args = parser.parse_args()
    assets()
    demos, train = layout()
    for i, demo in enumerate(demos, 1):
        fetch(demo, args.cache)
        if i % 100 == 0 or i == len(demos):
            print("Verified recordings", i, flush=True)
    windows(train)
