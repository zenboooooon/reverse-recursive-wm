"""Recover all 41 measured poses in each saved temperature-one, 32-candidate rollout."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from replay import replay
from e1_fixed10 import OUT, LEVELS
from replay import ROOT, ReplayFork, renderer_context, select_cases

INPUT = OUT / "sampling_t1_t2_k32"
DEST = OUT / "trajectory_t1_k32"


def poses(fork, prefix, wire):
    n = len(prefix) // 4
    path = fork.folder / "trace.csv"
    path.unlink(missing_ok=True)
    args = fork.args[:fork.args.index("-viddump")] + ["-nodraw"]
    replay(fork, prefix + wire + bytes(8), args, dict(fork.env, UV_GAMEPLAY_TRACE=str(path)))
    with path.open("rb") as stream:
        header = stream.readline().decode()
        # Every requested row is at the tail; avoid parsing a long demo prefix.
        stream.seek(max(stream.tell(), path.stat().st_size-32768))
        stream.readline()
        rows = [r for r in csv.DictReader([header,*[s.decode() for s in stream]])
                if r["event"]=="tic" and n <= int(r["consumed"]) <= n+40]
    assert [int(r["consumed"]) for r in rows] == list(range(n,n+41))
    return np.array([[float(r[k]) for k in ("x","y","z","yaw_deg")] for r in rows]), rows[-1]["map"]


def recover(probe):
    ctx=renderer_context(ROOT,dsda=probe.resolve())
    DEST.mkdir(exist_ok=True)
    def session(case):
        level,sid,_,command,movie=case
        records=json.loads((INPUT/f"{sid}.json").read_text())
        with TemporaryDirectory() as workspace:
            fork=ReplayFork(ctx,Path(workspace),command,movie)
            for record in records:
                t=record["start"]
                pool=record["pools"]["1"]
                assert (record["map"],record["session"])==(level,sid)
                cut=(t+movie["outgoing_command_offset"])*4
                prefix=fork.original[:cut]
                human,goal_map=poses(fork,prefix,fork.original[cut:cut+160])
                tracks=[]
                reached=[]
                for wire,old in zip(pool["commands"],pool["outcomes"],strict=True):
                    trace,end_map=poses(fork,prefix,bytes.fromhex(wire))
                    assert np.array_equal(trace[0],human[0])
                    distance=np.linalg.norm(trace[-1,:3]-human[-1,:3])
                    angle=abs((trace[-1,3]-human[-1,3]+180)%360-180)
                    success=end_map==goal_map and distance<=36 and angle<=15
                    assert np.allclose([distance,angle],[old["distance"],old["heading"]],rtol=0,atol=1e-6)
                    assert success==old["reached"]
                    tracks.append(trace)
                    reached.append(success)
                assert len(tracks)==32
                np.savez_compressed(DEST/f"{level}_{sid}_{t}.npz",paths=tracks,success=reached,
                                    start=human[0],target=human[-1],session=sid,frame=t,level=level)
    cases=[c for c in select_cases(ROOT,"test",2,718,40) if c[0] in LEVELS]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(session,cases))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("probe",type=Path)
    recover(p.parse_args().probe)
