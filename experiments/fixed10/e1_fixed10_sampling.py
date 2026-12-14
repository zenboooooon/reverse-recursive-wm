"""Compare nested 8/32-candidate pools on the original held-out demo prefixes."""
import os
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import mlflow
import numpy as np
import torch

from e1_fixed10 import OUT, HumanWM, sample_window, LEVELS
from e1_fixed10_eval import endpoint
from runtime import write
from replay import ROOT, ReplayFork, renderer_context, native_to_wire, select_cases
from endpoint_probe import execute, TARGET


def proposals(model, rgb, actions, seed, temperature, count):
    cmds,costs=model.propose(rgb,actions,torch.Generator().manual_seed(seed),
                             temperature=temperature,count=count)
    wires=[native_to_wire(cmd[:,:3],cmd[:,3]).hex() for cmd in cmds.numpy().reshape(count,40,4)]
    return wires,costs.tolist()


def main(extend_128=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    baseline=json.loads((OUT/"evaluation.json").read_text())
    previous={(r["session"],r["start"]):r for r in baseline["trials"]}
    ck=torch.load(OUT/"policy.pt",weights_only=True,map_location="cpu")
    assert ck["step"]==baseline["checkpoint_step"]
    model=HumanWM(ck["vocab"]).eval()
    model.load_state_dict(ck["model"])
    ctx=renderer_context(ROOT,dsda=TARGET/"dsda-probe")
    base_dir=OUT/"sampling_t1_t2_k32"
    out=OUT/"sampling_t1_k128" if extend_128 else base_dir
    temperatures=(1,) if extend_128 else (1,2)
    out.mkdir(exist_ok=True)
    segments={(r["session"],r["demo_sha256"]):r for r in map(json.loads,(ROOT/"training_uv_max.jsonl").read_text().splitlines())
              if r["split"]=="test" and r.get("segment_index",0)==0}

    def session(case):
        level,sid,_,command,movie=case
        segment=segments[sid,command["demo_sha256"]]
        results=[]
        saved={r["start"]:r for r in json.loads((base_dir/f"{sid}.json").read_text())} if extend_128 else {}
        with TemporaryDirectory() as workspace:
            fork=ReplayFork(ctx,Path(workspace),command,movie)
            for session_id,t in sorted(previous):
                if session_id!=sid: continue
                old=previous[sid,t]
                assert old["map"]==level
                rgb,actions=sample_window(segment["id"],t)
                cut=(t+movie["outgoing_command_offset"])*4
                prefix=fork.original[:cut]
                human=actions[4:].reshape(40,4)
                wire=native_to_wire(human[:,:3],human[:,3])
                assert wire==fork.original[cut:cut+160]
                before,target=execute(fork,prefix,wire,fork.original[cut+160:cut+168])
                rgb[4:-4]=0
                actions[4:]=0
                inputs=(model,torch.from_numpy(rgb)[None],torch.from_numpy(actions)[None])
                seed=int(sid[:8],16)+t
                known=dict(zip(old["commands"],old["outcomes"][:8],strict=True))
                pools={}
                for temp in temperatures:
                    if extend_128:
                        record=saved[t]
                        assert (record["session"],record["map"])==(sid,level)
                        pool=record["pools"]["1"]
                        wires,costs=list(pool["commands"]),list(pool["costs"])
                        assert len(wires)==len(costs)==32 and wires[:8]==old["commands"]
                        known.update(zip(wires,pool["outcomes"],strict=True))
                    elif temp==1:
                        wires,costs=list(old["commands"]),list(old["costs"])
                    else:
                        wires,costs=proposals(*inputs,seed,temp,8)
                        assert wires[0]==old["commands"][0]
                    extra_seed=seed+(2**33 if extend_128 else 2**32)
                    extra,extra_costs=proposals(*inputs,extra_seed,temp,97 if extend_128 else 25)
                    wires.extend(extra[1:])
                    costs.extend(extra_costs[1:])
                    for w in wires:
                        if w not in known:
                            shared,end=execute(fork,prefix,bytes.fromhex(w))
                            assert shared==before
                            known[w]=endpoint(end,target)
                    pools[str(temp)]=dict(commands=wires,costs=costs,outcomes=[known[w] for w in wires])
                results.append(dict(map=level,session=sid,start=t,pools=pools))
        write(out/f"{sid}.json",results)
        return results

    cases=[c for c in select_cases(ROOT,"test",2,718,40) if c[0] in LEVELS]
    with ThreadPoolExecutor(max_workers=6) as pool:
        trials=[r for group in pool.map(session,cases) for r in group]
    assert len(trials)==54 and {(r["session"],r["start"]) for r in trials}==set(previous)
    summary={}
    for temp in temperatures:
        for k in ((8,32,128) if extend_128 else (8,32)):
            pools=[r["pools"][str(temp)] for r in trials]
            hit=np.array([[o["reached"] for o in p["outcomes"][:k]] for p in pools])
            chosen=[np.argmin(p["costs"][:k]) for p in pools]
            summary[f"T{temp}_K{k}"]=dict(any_reached=int(hit.any(1).sum()),
                selected_reached=int(hit[np.arange(len(hit)),chosen].sum()),
                hits=int(hit.sum()),candidates=int(hit.size))
    assert summary["T1_K8"]["any_reached"] == sum(any(x["reached"] for x in r["outcomes"][:8]) for r in baseline["trials"])
    if extend_128:
        assert summary["T1_K32"]==json.loads((base_dir/"summary.json").read_text())["summary"]["T1_K32"]
    write(out/"summary.json",dict(checkpoint_step=ck["step"],cases=54,summary=summary))
    if not (OUT/"mlflow.json").exists():
        print(json.dumps(summary))
        return
    tracking=json.loads((OUT/"mlflow.json").read_text())
    client=mlflow.MlflowClient(os.environ.get("MLFLOW_TRACKING_URI","http://127.0.0.1:5000"))
    for arm,metrics in summary.items():
        if extend_128 and arm!="T1_K128":
            continue
        for key,value in metrics.items():
            client.log_metric(tracking["run_id"],f"sampling_{arm}_{key}",value,step=ck["step"])
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extend-128",action="store_true",help="Extend the saved temperature-1 pool from 32 to 128")
    main(parser.parse_args().extend_128)
