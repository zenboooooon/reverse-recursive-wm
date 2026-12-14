"""Paired gameplay test on held-out E1 demo prefixes, using native commands."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import mlflow

from e1_fixed10 import OUT, HumanWM, LEVELS, sample_window
from runtime import write
from replay import ROOT, ReplayFork, renderer_context, native_to_wire, select_cases
from endpoint_probe import execute, TARGET


def endpoint(state,target):
    distance = np.linalg.norm([state[k]-target[k] for k in ("x","y","z")])/65536
    yaw = abs((state["yaw"]-target["yaw"]+2**31)%2**32-2**31)*360/2**32
    same_map = all(state[k]==target[k] for k in ("episode","map"))
    return dict(distance=float(distance),heading=float(yaw),reached=bool(same_map and distance<=36 and yaw<=15))


def evaluate(rows):
    ck=torch.load(OUT/"policy.pt",map_location="cpu",weights_only=True)
    model=HumanWM(ck["vocab"]).eval()
    model.load_state_dict(ck["model"])
    ctx=renderer_context(ROOT,dsda=TARGET/"dsda-probe")
    first={r["id"] for r in map(json.loads,(ROOT/"training_uv_max.jsonl").read_text().splitlines())
           if r.get("segment_index",0)==0}
    segments={(r["session"],r["demo_sha256"]):r for r in rows if r["id"] in first}
    trials=[]
    for level,sid,_,command,movie in select_cases(ROOT,"test",2,718,40):
        if level not in LEVELS: continue
        row=segments[sid,command["demo_sha256"]]
        with TemporaryDirectory() as tmp:
            fork=ReplayFork(ctx,Path(tmp),command,movie)
            for t in np.linspace(20,row["frames"]-49,5).astype(int)[1:-1]:
                rgb,actions=sample_window(row["id"],int(t))
                cut=(int(t)+movie["outgoing_command_offset"])*4
                prefix=fork.original[:cut]
                moves=actions[4:].reshape(40,4)
                human=native_to_wire(moves[:,:3],moves[:,3])
                assert human==fork.original[cut:cut+160]
                before,target=execute(fork,prefix,human,fork.original[cut+160:cut+168])
                assert before["map"]==target["map"]==command["start_map"]
                # Only the start history and the last four goal images are observable.
                rgb[4:-4]=0
                actions[4:]=0
                seed=int(sid[:8],16)+int(t)
                cmds,cost=model.propose(torch.from_numpy(rgb)[None],torch.from_numpy(actions)[None],
                                        torch.Generator().manual_seed(seed))
                wires=[]
                for cmd in cmds.numpy().reshape(8,40,4):
                    wires.append(native_to_wire(cmd[:,:3],cmd[:,3]))
                outcomes=[]
                for wire in [*wires,bytes(160),human]:
                    shared,state=execute(fork,prefix,wire)
                    assert shared==before
                    outcomes.append(endpoint(state,target))
                assert outcomes[-1]["reached"] and outcomes[-1]["distance"]==0
                trials.append(dict(map=level,session=sid,start=int(t),costs=cost.tolist(),
                                   commands=[w.hex() for w in wires],outcomes=outcomes,selected=int(cost.argmin())))
        write(OUT/"evaluation_partial.json",trials)
    assert set(r["map"] for r in trials)==LEVELS
    metrics={}
    for group in ["all",*sorted(LEVELS)]:
        rs=[r for r in trials if group=="all" or r["map"]==group]
        for name,fn in dict(dynamics=lambda r:r["outcomes"][r["selected"]]["reached"],
                            single=lambda r:r["outcomes"][0]["reached"],
                            any8=lambda r:any(o["reached"] for o in r["outcomes"][:8]),
                            uniform_expected=lambda r:np.mean([o["reached"] for o in r["outcomes"][:8]]),
                            noop=lambda r:r["outcomes"][-2]["reached"],
                            human=lambda r:r["outcomes"][-1]["reached"]).items():
            metrics[f"test_{group}_{name}"]=float(np.mean([fn(r) for r in rs]))
    write(OUT/"evaluation.json",dict(checkpoint_step=ck["step"],cases=len(trials),metrics=metrics,trials=trials))
    if mlflow.active_run():
        mlflow.log_params(dict(evaluation_checkpoint_step=ck["step"],evaluation_cases=len(trials),
                               temperature=1,proposal_count=8,position_tolerance=36,heading_tolerance=15))
        mlflow.set_tags({"evaluation_path":str(OUT/"evaluation.json"),"checkpoint_path":str(OUT/"policy.pt")})
    return metrics


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    rows = json.loads((OUT/"manifest.json").read_text())
    print(evaluate([row for row in rows if row["split"]=="test"]))
