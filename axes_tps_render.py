"""Camera-only DSDA replay. Store the same 196x147 JPEG stream that A256 uses, without unused sensors."""

import fcntl
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from render_dsda_human_multimap import (
    HERE,
    ROOT,
    available_iwad,
    load_rows,
    prepare_input,
    probe_replay,
    renderer_context,
    run_port,
)

B = HERE / "runs/axes_tps_a256"
UV = HERE / "runs/axes_uv"
BANK = HERE / "data/tps"
ENGINE = HERE / "runs/uvmax_chase/dsda-chase"


def write(p, d):
    tmp = p.with_suffix(".tmp-" + str(os.getpid()))
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(p)


def context():
    global ctx, old
    cv2.setNumThreads(1)
    ctx = renderer_context(dsda=ENGINE)
    old = renderer_context(dsda=HERE / "data/uvmax_e1_rgbdm196/engine/dsda-doom")


def verify(rows):
    sub = BANK / rows[0]["demo_sha256"]
    meta = json.loads((sub / "ok.json").read_text())
    assert meta["frames"] == sum(r["frames"] for r in rows)
    for r in rows:
        f = sub / r["id"]
        ix = np.load(str(f) + ".npy")
        assert (
            ix.shape == (r["frames"] + 1,)
            and ix[0] == 0
            and (np.diff(ix) > 0).all()
            and ix[-1] == Path(str(f) + ".rgb").stat().st_size
        )
        with open(str(f) + ".rgb", "rb") as a:
            for i in (0, r["frames"] // 2, r["frames"] - 1):
                a.seek(ix[i])
                assert cv2.imdecode(np.frombuffer(a.read(ix[i + 1] - ix[i]), np.uint8), 1).shape == (
                    147,
                    196,
                    3,
                )
    return meta["frames"]


def render(job):
    demo, rows = job
    key = demo["demo_sha256"]
    dest = BANK / key
    if dest.exists():
        return verify(rows)
    r = rows[0]
    assert all(x["demo_sha256"] == key and x["source"] == "human-play" and x["fps"] == 35 for x in rows)
    iwad = available_iwad(ctx, demo)
    spec = r if r.get("complevel") else probe_replay(old, demo, iwad)
    cl = spec["complevel"]
    patch = ctx.e1m1 if spec.get("map_wad_sha256") else None
    if patch:
        assert ctx.hashes[patch] == spec["map_wad_sha256"]
    if spec.get("iwad_sha256"):
        assert ctx.hashes[iwad] == spec["iwad_sha256"]
    if shutil.disk_usage(BANK).free < (25 if __name__ == "__main__" else 1) * 1024**3:
        raise OSError("space low")
    with tempfile.TemporaryDirectory(dir=BANK) as td:
        p = Path(td)
        prepare_input(ctx, demo, p)
        before = run_port(old, p, demo, iwad, patch, cl, False)
        trace = (p / "trace.gst").read_bytes()
        parts = run_port(ctx, p, demo, iwad, patch, cl, True)
        assert before == parts and trace == (p / "trace.gst").read_bytes(), key
        movie = cv2.VideoCapture(str(p / "movie.mp4"), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        assert movie.get(5) == 35 and movie.get(3) == 320 and movie.get(4) == 240
        out = p / "packed"
        out.mkdir()
        pos = 0
        for x in sorted(rows, key=lambda a: a.get("segment_index", 0)):
            part = parts[x.get("segment_index", 0)]
            offset = x.get("video_frame_offset", 0)
            n = x["frames"]
            assert (
                part["map"] == x["level"]
                and offset == part["video_frame_offset"]
                and part["incoming_command_offset"] == x["incoming_command_offset"]
                and part["outgoing_command_offset"] == x["outgoing_command_offset"]
            )
            assert n + offset <= movie.get(7) and (part["frames"] == n or x.get("legacy"))
            assert pos <= offset
            for j in range(pos, offset):
                assert movie.grab()
            ix = np.zeros(n + 1, np.int64)
            with (out / (x["id"] + ".rgb")).open("wb") as f:
                for i in range(n):
                    ok, img = movie.read()
                    assert ok, (key, i)
                    small = cv2.resize(img, (196, 147), interpolation=cv2.INTER_AREA)
                    ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    assert ok
                    f.write(jpg)
                    ix[i + 1] = f.tell()
            np.save(out / (x["id"] + ".npy"), ix)
            pos = offset + n
        movie.release()
        write(
            out / "ok.json",
            dict(
                frames=sum(x["frames"] for x in rows),
                trace_sha256=hashlib.sha256(trace).hexdigest(),
                demo=key,
                cl=cl,
                patch=spec.get("map_wad_sha256"),
                segments=[x["id"] for x in rows],
            ),
        )
        out.rename(dest)
    return verify(rows)


def main(tag, workers):
    groups = defaultdict(list)
    data = load_rows(UV / "episodes.jsonl")
    for r in data:
        if (r["category"] == "UV Max") == (tag == "max"):
            groups[r["demo_sha256"]].append(r)
    demos = {d["demo_sha256"]: d for d in load_rows(ROOT / "commands.jsonl")}
    jobs = [(demos[k], rs) for k, rs in groups.items()]

    def priority(job):
        demo, rs = job
        return (not (BANK / demo["demo_sha256"]).exists(), -demo["num_tics"])

    jobs.sort(key=priority)
    total = sum(r["frames"] for _, rs in jobs for r in rs)
    assert (len(jobs), total) == ((452, 4541262) if tag == "max" else (1438, 8906917))
    started = time.time()
    frames = 0
    errors = {}
    count = 0

    def save():
        st = dict(
            verified=count,
            demos=len(jobs),
            frames=frames,
            total=total,
            errors=len(errors),
            started=started,
            stamp=time.time(),
        )
        write(B / (tag + ".json"), st)
        return st

    save()
    with ProcessPoolExecutor(workers, initializer=context) as pool:
        fs = {pool.submit(render, job): job[0]["demo_sha256"] for job in jobs}
        for f in as_completed(fs):
            try:
                frames += f.result()
                count += 1
            except Exception:
                errors[fs[f]] = traceback.format_exc()
                print("ERROR", fs[f], errors[fs[f]][-600:], flush=True)
                write(B / (tag + "_errors.json"), errors)
                if len(errors) > 10:
                    for q in fs:
                        q.cancel()
                    raise
            st = save()
            if count % 10 == 0 or count == 1:
                print(st, flush=True)
    if errors or frames != total:
        raise RuntimeError(f"{tag} errors={len(errors)}")
    write(B / (tag + "_done.json"), save())


if __name__ == "__main__":
    tag = sys.argv[1]
    assert tag in ("max", "extra")
    B.mkdir(exist_ok=True)
    BANK.mkdir(exist_ok=True, mode=0o700)
    assert BANK.stat().st_uid == os.getuid()
    with (B / (tag + ".lock")).open("a") as l:
        fcntl.flock(l, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(tag, int(sys.argv[2]))
