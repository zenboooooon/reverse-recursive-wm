"""Rebuild inputs from public archives. No training or access to an old checkout."""
import argparse
import hashlib
import json

import shutil

import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from decode import decode_lmp
from render_dsda_human_multimap import (ROOT, ASSETS, LEGACY, available_iwad,
    digest, load_rows, probe_replay, renderer_context)

I = Path("inputs")
UV = Path("runs/axes_uv")
BANK = ROOT.parent / "uvmax_e1_rgbdm196"
BRANCH = ROOT.parent / "e1_fixed10_random_branches_s1701"


def layout():
    for folder in (ROOT, LEGACY, UV, BANK, BRANCH, Path("runs/axes_v1"), Path("runs/axes_v2")):
        folder.mkdir(parents=True, exist_ok=True)
    for file in ("commands.jsonl", "videos.jsonl", "training_uv_max.jsonl"):
        shutil.copyfile(I / file, ROOT / file)
    for file in ("train.jsonl", "episodes.jsonl", "schedule.npy", "initial.pt", "vocab.json"):
        dest = UV / file
        if not dest.exists() or digest(dest) != digest(I / file):
            shutil.copyfile(I / file, dest)
    shutil.copyfile(I / "legacy.jsonl", LEGACY / "videos.jsonl")
    shutil.copyfile(I / "train_ids.json", "runs/axes_v1/train_ids.json")
    shutil.copyfile(I / "manifest_4320_starts.json", BRANCH / "manifest_4320_starts.json")
    rows = [r for r in load_rows(UV / "episodes.jsonl") if r["category"] == "UV Max"]
    (BANK / "episodes.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))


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
            req = urllib.request.Request(url, headers={"User-Agent": "DoomHumanReplayDataset/1.0 (academic gameplay research)"})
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
    np.savez_compressed(dest, **arrays)


def render(job):
    from uvmax_sensors import capture
    demo, rows = job
    if not (BANK / demo["demo_sha256"]).is_dir():
        if not rows[0].get("complevel"):
            ctx = renderer_context(dsda=BANK / "engine/dsda-doom")
            spec = probe_replay(ctx, demo, available_iwad(ctx, demo))
            for row in rows:
                row.update(complevel=spec["complevel"], map_wad_sha256=spec.get("map_wad_sha256"))
        capture((BANK, demo, rows))
    for row in rows:
        stem = BANK / demo["demo_sha256"] / row["id"]
        ix = np.load(stem.with_suffix(".npy"))
        if (ix.shape != (row["frames"],3) or ix[0,0] != 0
                or ix[-1,2] != stem.with_suffix(".pack").stat().st_size
                or not (np.diff(ix,axis=1)>0).all() or not (ix[1:,0]==ix[:-1,2]).all()):
            raise ValueError(f"Broken frame bank {stem}")
    return demo["demo_sha256"]


def verify(folder, name, groups):
    checked = 0
    changed = []
    for line in (I / name).read_text().splitlines():
        sha, file = line.split()
        if file.split("/")[0] in groups:
            if digest(folder / file) != sha:
                if file.endswith("actions.npy"):
                    raise ValueError(f"Original actions differ for {file}")
                changed.append(file)
            checked += 1
    report = Path("runs") / (name+".differences.json")
    report.write_text(json.dumps(changed,indent=2))
    print(name, checked, "checked,", len(changed), "byte differences, see",report, flush=True)
    return checked


def dev():
    import torch
    from e1_fixed10_sensors import sample_window
    windows = np.load(I / "dev.npz")
    frames = np.lib.format.open_memmap("runs/axes_v2/dev.npy", mode="w+", dtype="uint8",
                                       shape=(512,14,5,192,192))
    for n, (key, tick, actions) in enumerate(zip(windows["key"], windows["t"], windows["a"], strict=True)):
        frames[n], decoded = sample_window(key, tick)
        np.testing.assert_array_equal(decoded, actions)
    frames.flush()
    torch.save({"a":torch.from_numpy(windows["a"])}, "runs/axes_v1/dev.pt")


def branches(workers):
    from e1_fixed10_branches import build_start
    from uvmax_lower_eval import select_cases
    cases = {c[3]["demo_sha256"]: c for c in select_cases(ROOT,"train",20,1701,40)}
    rows = json.loads((I / "manifest_4320_starts.json").read_text())["records"]
    jobs = [(cases[r["demo_sha256"]],r["segment"],r["start"]) for r in rows]
    with ProcessPoolExecutor(workers) as pool:
        for n,(got,expected) in enumerate(zip(pool.map(build_start,jobs),rows,strict=True),1):
            if got != expected:
                raise ValueError(f"Branch donors changed at {expected['directory']}")
            if n % 50 == 0:
                print("branches", n, flush=True)
    if verify(BRANCH, "branches.sha256", {r["directory"] for r in rows}) != 4320*3:
        raise ValueError("Incomplete branch manifest")
    Path("runs/branches.ready").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("layout","replay","eval","train","branches","commands"))
    parser.add_argument("--cache", type=Path, help="Optional existing folder containing archives/doom/")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    layout()
    if args.stage == "layout":
        return
    if args.stage == "branches":
        branches(args.workers)
        return
    from uvmax_lower_eval import select_cases
    selected = {c[3]["demo_sha256"] for c in select_cases(ROOT,"test",2,718,40)}
    if len(selected) != 18:
        raise ValueError("Expected 18 recordings")
    groups = defaultdict(list)
    for row in load_rows(UV / "episodes.jsonl"):
        if args.stage in ("train","commands") or row["demo_sha256"] in selected:
            groups[row["demo_sha256"]].append(row)
    demos = {r["demo_sha256"]:r for r in load_rows(ROOT / "commands.jsonl")}
    for n,key in enumerate(groups,1):
        fetch(demos[key], args.cache)
        if n % 100 == 0:
            print("demos", n, flush=True)
    print("verified demos",len(groups),flush=True)
    if args.stage == "commands":
        return
    for name,sha in (("doom1.wad","1d7d43be501e67d927e415e0b8f3e29c3bf33075e859721816f652a526cac771"),
                     ("E1M1.wad","2ee20cc35794d6a26995d70e001a856387b570c49e79d8e28a08235a22728aee")):
        if digest(ASSETS / name) != sha:
            raise ValueError(f"Wrong {name}")
    if args.stage == "replay":
        return
    with ProcessPoolExecutor(args.workers) as pool:
        for n,_ in enumerate(pool.map(render, [(demos[k],v) for k,v in groups.items()]),1):
            if n % 10 == 0:
                print("rendered", n, flush=True)
    if verify(BANK, "banks.sha256", groups) != 2*sum(map(len,groups.values())):
        raise ValueError("Incomplete bank manifest")
    if args.stage == "train":
        dev()
        (UV/"ready.json").write_text(json.dumps({"segments":3040, "demos":1890}))


if __name__ == "__main__":
    main()
