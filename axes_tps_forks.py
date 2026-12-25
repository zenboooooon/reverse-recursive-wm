"""Regenerate negative examples by replaying archived donor indices in the TPS engine."""

import fcntl
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from axes_dino_swaps import DEST as BR
from axes_dino_swaps import ScreenSwaps
from axes_tps_render import ENGINE, ROOT, B, load_rows, renderer_context, write
from commands import commands, index, records
from fork import ReplayFork, native_to_wire, replay
from render_dsda_human_multimap import digest


def wire_of(actions):
    a = actions.reshape(-1, 4)
    return native_to_wire(a[:, :3], a[:, 3])


def continuation(fork, t, wire, steps):
    folder = fork.folder
    stream = fork.original[: (t + 2) * 4] + wire + bytes(8)
    for name in ["fork.gst", "movie.mp4"]:
        (folder / name).unlink(missing_ok=True)
    replay(fork, stream, [*fork.args, "-skiptic", str(t - 25)], fork.env)
    trace = np.fromfile(folder / "fork.gst", dtype="<i4", offset=8).reshape(-1, 9)
    nt = len(wire) // 4
    poses = trace[(trace[:, 8] >= t + 1) & (trace[:, 8] <= t + 1 + nt)]
    np.testing.assert_array_equal(poses[:, 8], np.arange(t + 1, t + 2 + nt))
    assert (poses[:, 6] == fork.command["start_map"]).all()
    movie = cv2.VideoCapture(str(folder / "movie.mp4"), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        assert int(movie.get(7)) in (26 + nt, 27 + nt)
        out = np.zeros((len(steps), 3, 192, 192), np.uint8)
        for i in range(25 + 4 * max(steps)):
            assert movie.grab()
            if i < 24 or i % 4 or (i - 24) // 4 not in steps:
                continue
            j = steps.index((i - 24) // 4)
            ok, pix = movie.retrieve()
            assert ok
            small = cv2.resize(pix, (196, 147), interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 95])
            assert ok
            out[j, :, 24:168] = cv2.resize(
                cv2.imdecode(jpg, 1)[:, :, ::-1], (192, 144), interpolation=cv2.INTER_AREA
            ).transpose(2, 0, 1)
        return out, poses[::4]
    finally:
        movie.release()


@lru_cache(maxsize=1)
def donors():
    return {
        k: commands(r, extra=1)
        for k, r in records().items()
        if r["split"] == "train" and r["category"] == "UV Max"
    }


def branch_actions(r, subset=None):
    assert (
        r["source"] == "random-branch" and r["prefix_source"] == "human-play" and r["split"] == "train"
    )
    bank = donors() if subset is None else subset
    a, v = bank[r["segment"]]
    t = r["start"]
    assert v[t - 15 : t + 1].all()
    prefix = a[t - 15 : t + 1].reshape(4, 4, 4)
    seq = []
    for path in r["donors"]:
        chunks = []
        for key, i in path:
            actions, valid = bank[key]
            assert len(valid[i : i + 4]) == 4 and valid[i : i + 4].all()
            chunks.append(actions[i : i + 4])
        seq.append(np.concatenate([prefix, np.stack(chunks)]))
    actions = np.asarray(seq, dtype=np.int32)
    assert actions.shape == (8, 14, 4, 4)
    return actions


def verify(r):
    p = BR / r["directory"]
    assert digest(p / "actions.npy") == r["actions_sha256"], p
    for name, shape in [("history", (4, 3, 192, 192)), ("future", (8, 4, 3, 192, 192))]:
        a = np.load(p / (name + ".npy"), mmap_mode="r")
        assert a.dtype == np.uint8 and a.shape == shape


def start(r, subset=None):
    from axes_tps_data import history

    out = BR / r["directory"]
    if out.exists():
        verify(r)
        return
    actions = branch_actions(r, subset)
    t = r["start"]
    k = r["demo_sha256"]
    with tempfile.TemporaryDirectory(dir=BR) as td:
        tmp = Path(td)
        f = ReplayFork(ctx, tmp, demos[k], movies[k])
        (tmp / "fork.cfg").write_text(ctx.cfg)
        future = np.empty((8, 4, 3, 192, 192), np.uint8)
        origin = None
        for i, a in enumerate(actions):
            assert wire_of(a[:4]) == f.original[(t + 2 - 16) * 4 : (t + 2) * 4]
            future[i], track = continuation(f, t, wire_of(a[4:]), [1, 2, 3, 4])
            if origin is None:
                origin = track[0, :4]
            np.testing.assert_array_equal(origin, track[0, :4])
        stage = tmp / "ready"
        stage.mkdir()
        np.save(stage / "future.npy", future)
        np.save(stage / "history.npy", history(r))
        np.save(stage / "actions.npy", actions)
        assert digest(stage / "actions.npy") == r["actions_sha256"]
        stage.rename(out)


def main(n):
    global ctx, demos, movies
    ctx = renderer_context(dsda=ENGINE)
    demos = {r["demo_sha256"]: r for r in load_rows(ROOT / "commands.jsonl")}
    movies = {r["demo_sha256"]: r for r in index("fork_maps")}
    cv2.setNumThreads(1)
    donors()
    rows = ScreenSwaps().rows
    BR.mkdir(exist_ok=True)
    begin = time.time()
    with ThreadPoolExecutor(n) as pool:
        jobs = [pool.submit(start, r) for r in rows]
        for i, f in enumerate(as_completed(jobs), 1):
            try:
                f.result()
            except Exception:
                for q in jobs:
                    q.cancel()
                raise
            if i % 10 == 0 or i in (1, len(rows)):
                st = dict(starts=i, total=len(rows), branches=i * 8, stamp=time.time(), started=begin)
                write(B / "forks.json", st)
                if i == 1 or i % 100 == 0:
                    print(st, flush=True)
    write(B / "forks_done.json", st)


if __name__ == "__main__":
    with (B / "forks.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(int(sys.argv[1]))
