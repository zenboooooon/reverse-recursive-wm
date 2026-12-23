"""Build measured 40-tic counterfactual continuations from training demos only."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

import e1_fixed10_sensors as sensors
import subprocess
def replay(fork, commands, args, env):
    (fork.folder / "fork.lmp").write_bytes(fork.header + commands + b"\x80")
    proc = subprocess.run(args, env=env, cwd=fork.folder, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=120)
    if proc.returncode or f"Timed {len(commands)//4} gametics".encode() not in proc.stdout:
        raise RuntimeError(proc.stdout[-1000:])

from map01_latent_queue import write
from uvmax_lower_eval import ROOT, ReplayFork, native_to_wire, renderer_context, select_cases

DEST = sensors.ROOT.parent / "e1_fixed10_random_branches_s1701"
MANIFEST = DEST / "manifest.json"
EXPANDED_MANIFEST = DEST / "manifest_4320_starts.json"
SEED, SESSIONS, STARTS, BRANCHES = 1701, 20, 3, 8


@lru_cache(maxsize=1)
def context():
    cv2.setNumThreads(1)
    return renderer_context(ROOT, dsda=sensors.ROOT / "engine/dsda-doom")


def draw_actions(rng, donors):
    chunks, sources = [], []
    while len(chunks) < 10:
        key = donors[rng.integers(len(donors))]
        native, valid = sensors.commands(key)
        i = int(rng.integers(1, min(len(native),len(valid))-3))
        chunk = native[i:i+4]
        if valid[i:i+4].all() and not (chunk[:,3] & 128).any() and not (chunk[:,2] % 256).any():
            chunks.append(chunk)
            sources.append([key,i])
    return np.stack(chunks).astype(np.int32),sources


def capture(fork, t, wire, mapnum, expected, *, allow_short_tail=False):
    # The first-map video frame t follows native commands [0, t+2).
    if not wire or len(wire)%16:
        raise ValueError("Expected whole four-tic decisions")
    future_tics=len(wire)//4
    n = t + 2
    p = fork.folder
    stream = fork.original[:n*4] + wire + bytes(8)
    for name in ("fork.gst","movie.mp4","dm"):
        (p/name).unlink(missing_ok=True)
    replay(fork,stream,[*fork.args,"-skiptic",str(t-25)],dict(fork.env, DSDA_SENSOR_FILE=str(p/"dm")))
    ghost = np.fromfile(p/"fork.gst", dtype="<i4",offset=8).reshape(-1,9)
    # Ghost clock starts at 1 after command index 1.
    poses = ghost[(ghost[:,8]>=t+1) & (ghost[:,8]<=t+1+future_tics)]
    if len(poses)!=future_tics+1 or not (poses[:,6]==mapnum).all():
        return None
    np.testing.assert_array_equal(poses[:,8], np.arange(t+1,t+2+future_tics))
    raw = np.memmap(p/"dm",dtype="<u2",mode="r",offset=8).reshape(-1,240,320,2)
    movie = cv2.VideoCapture(str(p/"movie.mp4"),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    try:
        # The last requested observation is 24+future_tics. A missing trailing
        # padding frame is safe only with the prefix checks below.
        valid_lengths=(26+future_tics,27+future_tics) if allow_short_tail else (27+future_tics,)
        if len(raw) not in valid_lengths or int(movie.get(cv2.CAP_PROP_FRAME_COUNT))!=len(raw):
            return None
        future = []
        for i in range(25+future_tics):
            ok,bgr = movie.read()
            if not ok:
                raise IOError("Missing branch RGB frame")
            if i<12 or i%4: continue
            dm=cv2.resize(raw[i],(196,147),interpolation=cv2.INTER_NEAREST_EXACT)
            depth=np.minimum(dm[:,:,0]//8,255).astype(np.uint8)
            enemy=(dm[:,:,1]!=0).astype(np.uint8)*255
            if i<=24:
                # All four unmodified prefix observations must have exactly the cached sensors.
                np.testing.assert_array_equal(np.stack((depth,enemy)),expected[(i-12)//4])
                continue
            small=cv2.resize(bgr,(196,147),interpolation=cv2.INTER_AREA)
            ok,jpeg=cv2.imencode(".jpg",small,[cv2.IMWRITE_JPEG_QUALITY,95])
            if not ok: raise IOError("Could not encode branch RGB")
            rgb=cv2.imdecode(jpeg,cv2.IMREAD_COLOR)[:,:,::-1]
            frame=np.zeros((5,192,192),np.uint8)
            frame[:3,24:168]=cv2.resize(rgb,(192,144),interpolation=cv2.INTER_AREA).transpose(2,0,1)
            frame[3:,24:168]=cv2.resize(np.stack((depth,enemy),-1),(192,144),interpolation=cv2.INTER_NEAREST_EXACT).transpose(2,0,1)
            future.append(frame)
        return np.stack(future),poses[::4,:4].copy()
    finally:
        movie.release()


def build_start(job):
    case,key,t = job
    level,sid,_,demo,movie = case
    ref=sensors.recordings()[key]
    assert ref['split']=='train' and ref['session']==sid and ref['level']==level
    dest=DEST/f"{key}_{t}"
    if dest.is_dir():
        return json.loads((dest/"record.json").read_text())
    rng=np.random.default_rng([SEED,int(sid[:8],16),t])
    donors=sorted(r['id'] for r in sensors.recordings().values() if r['split']=='train')
    history,actions=sensors.sample_window(key,t)
    expected=[sensors.bank(key)[j][3:,24:171] for j in range(t-12,t+1,4)]
    with tempfile.TemporaryDirectory(dir=DEST) as td, tempfile.TemporaryDirectory() as render:
        stage=Path(td)/"data";stage.mkdir()
        fork=ReplayFork(context(),Path(render),demo,movie)
        (fork.folder/"fork.cfg").write_text(context().cfg)
        cut=(t+2)*4
        human=actions[4:].reshape(-1,4)
        assert native_to_wire(human[:,:3],human[:,3])==fork.original[cut:cut+160]
        future=np.lib.format.open_memmap(stage/"future.npy",mode="w+",dtype=np.uint8,shape=(BRANCHES,10,5,192,192))
        commands=[]; labels=[]; poses=[]; seen=set()
        for _ in range(128):
            chunk,sources=draw_actions(rng,donors)
            flat=chunk.reshape(40,4)
            wire=native_to_wire(flat[:,:3],flat[:,3])
            if wire in seen or wire==fork.original[cut:cut+160]:continue
            result=capture(fork,t,wire,int(level[-1]),expected)
            if result is None:continue
            frames,path=result
            if poses: np.testing.assert_array_equal(path[0],poses[0][0])
            seen.add(wire)
            future[len(commands)]=frames
            poses.append(path);commands.append(chunk);labels.append(sources)
            if len(commands)==BRANCHES:break
        if len(commands)!=BRANCHES:raise ValueError(f"Insufficient in-map branches at {key} {t}")
        del future
        np.save(stage/"history.npy",history[:4])
        np.save(stage/"actions.npy",np.stack([np.concatenate([actions[:4],chunk]) for chunk in commands]))
        np.save(stage/"poses.npy",np.stack(poses))
        record=dict(source="random-branch",prefix_source="human-play",split="train",session=sid,level=level,
                    demo_sha256=ref["demo_sha256"],segment=key,start=t,directory=dest.name,
                    donors=labels,branches=BRANCHES)
        write(stage/"record.json",record)
        stage.rename(dest)
    return record
