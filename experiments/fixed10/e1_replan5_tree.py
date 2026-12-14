"""Exhaustive execution of the sampled 16-by-16, two-decision tree."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import os
import mlflow
import numpy as np
import torch

from replay import executed
from e1_fixed10 import HumanWM, LEVELS, run_dir, sample_window
from e1_fixed10_eval import endpoint
from runtime import write
from endpoint_probe import TARGET, execute
from replay import ROOT, ReplayFork, renderer_context, native_to_wire, select_cases
from replay import recent


def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    run=run_dir(True,5)
    dest=run/"tree16x16"
    checkpoint=run/"policy.pt"
    digest=sha256(checkpoint.read_bytes()).hexdigest()
    ck=torch.load(checkpoint,map_location="cpu",weights_only=True)
    model=HumanWM(ck["vocab"],remaining_conditioned=True).eval()
    model.load_state_dict(ck["model"])
    baseline=json.loads((run/"evaluation.json").read_text())
    assert baseline["step"]==ck["step"]
    cases=[c for c in select_cases(ROOT,"test",2,718,40) if c[0] in LEVELS]
    render=renderer_context(ROOT)
    score=renderer_context(ROOT,dsda=TARGET/"dsda-probe")
    segments={(r["session"],r["demo_sha256"]):r for r in map(json.loads,(ROOT/"training_uv_max.jsonl").read_text().splitlines())
              if r["split"]=="test" and r.get("segment_index",0)==0}

    def propose(rgb,a,seed,h):
        cmds,costs=model.propose(torch.from_numpy(rgb)[None],torch.from_numpy(a)[None],
                                 torch.Generator().manual_seed(seed),h=h,count=16,
                                 temperature=1,scoring="trajectory")
        blocks=[]
        for cmd in cmds[:,:5].numpy().reshape(16,20,4):
            blocks.append(native_to_wire(cmd[:,:3],cmd[:,3]))
        return blocks,costs.tolist()

    def session(case):
        level,sid,_,cmd,movie=case
        segment=segments[sid,cmd["demo_sha256"]]
        records=[]
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/"game").mkdir()
            (d/"probe").mkdir()
            game=ReplayFork(render,d/"game",cmd,movie)
            probe=ReplayFork(score,d/"probe",cmd,movie)
            for ref in baseline["trials"]:
                if ref["session"]!=sid: continue
                t=ref["start"]
                assert ref["map"]==level
                file=dest/"cases"/f"{sid}_{t}.json"
                if file.exists():
                    saved=json.loads(file.read_text())
                    assert saved["checkpoint_sha256"]==digest
                    records.append(saved)
                    continue
                rgb,a=sample_window(segment["id"],t)
                cut=(t+movie["outgoing_command_offset"])*4
                prefix=game.original[:cut]
                human=a[4:].reshape(40,4)
                wire=native_to_wire(human[:,:3],human[:,3])
                assert wire==game.original[cut:cut+160]
                start,target=execute(probe,prefix,wire,game.original[cut+160:cut+168])
                assert start["map"]==target["map"]==cmd["start_map"]
                rgb[:4]=torch.stack(recent(game,prefix,13)[::4]).numpy()
                rgb[4:-4]=0
                a[4:]=0
                seed=int(sid[:8],16)+t
                first,cost=propose(rgb,a,seed,10)
                branches=[]
                for i,block in enumerate(first):
                    initial,mid=execute(probe,prefix,block)
                    assert initial==start
                    rgb[:4]=torch.stack(recent(game,prefix+block,13)[::4]).numpy()
                    a[:4]=np.stack([executed(block[j:j+16]) for j in range(16,80,16)])
                    seed2=seed+(5+i)*2**32
                    second,cost2=propose(rgb,a,seed2,5)
                    leaves=[]
                    for follow in second:
                        observed,end=execute(probe,prefix+block,follow)
                        assert observed==mid
                        leaves.append(dict(commands=follow.hex(),**endpoint(end,target)))
                    branches.append(dict(commands=block.hex(),seed=seed2,costs=cost2,leaves=leaves))
                record=dict(map=level,session=sid,start=t,checkpoint_sha256=digest,seed=seed,
                            costs=cost,branches=branches)
                write(file,record)
                records.append(record)
                print(level,t,sum(l["reached"] for b in branches for l in b["leaves"]),flush=True)
        return records

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows=[r for group in pool.map(session,cases) for r in group]
    assert len(rows)==54 and {(r["session"],r["start"]) for r in rows}=={(r["session"],r["start"]) for r in baseline["trials"]}
    totals=Counter()
    maps={}
    for r in rows:
        branches=r["branches"]
        assert len(branches)==16 and all(len(b["leaves"])==16 for b in branches)
        values=[(b["commands"]+l["commands"],l["reached"]) for b in branches for l in b["leaves"]]
        unique=dict(values)
        assert all(unique[w]==hit for w,hit in values)
        hits=sum(hit for _,hit in values)
        b=branches[int(np.argmin(r["costs"]))]
        counts=dict(trials=256,hits=hits,sites=1,reachable=int(hits>0),unique=len(unique),
                    unique_hits=sum(unique.values()),chosen=int(b["leaves"][int(np.argmin(b["costs"]))]["reached"]))
        totals.update(counts)
        maps.setdefault(r["map"],Counter()).update(counts)
    write(dest/"summary.json",dict(step=ck["step"],checkpoint_sha256=digest,temperature=1,
                                   branching=[16,16],totals=totals,maps=maps))
    print(totals,flush=True)
    tracking=json.loads((run/"mlflow.json").read_text())
    client=mlflow.MlflowClient(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    for name,value in totals.items():
        client.log_metric(tracking["run_id"],f"tree16x16_{name}",int(value),step=ck["step"])


if __name__=="__main__":
    main()
