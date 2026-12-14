"""Evaluate frozen human-only diffusion policies with the last four demonstrated goal actions."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import os
import mlflow
import numpy as np
import torch

from e1_fixed10 import LEVELS, SENSOR_OUT, make_policy
from e1_fixed10_eval import endpoint
from e1_fixed10_sensors import sample_window
from runtime import exclusive, write
from endpoint_probe import TARGET, execute
from replay import ROOT, ReplayFork, native_to_wire, renderer_context, select_cases


def read(path):
    return json.loads(path.read_text())


def arm(model, frames, actions, seed, enabled):
    a = actions.copy()
    a[4:-4 if enabled else None] = 0
    inputs = torch.from_numpy(frames)[None], torch.from_numpy(a)[None]
    pools = []
    for count, offset in ((8, 0), (25, 2**32)):
        pools.append(model.propose(*inputs, torch.Generator().manual_seed(seed+offset),
                                   count=count, temperature=1., scoring="both", goal_actions=enabled))
    commands, costs, path_costs = [torch.cat((x, y[1:])) for x,y in zip(*pools, strict=True)]
    wires = [native_to_wire(c[:, :3], c[:, 3]).hex() for c in commands.numpy().reshape(32,40,4)]
    return dict(commands=wires, costs=costs.tolist(), trajectory_costs=path_costs.tolist())


def arm_scores(pool, human):
    hits = np.array([v["reached"] for v in pool["outcomes"]],dtype=bool)
    assert len(hits)==len(pool["costs"])==len(pool["trajectory_costs"])==len(pool["commands"])==32
    chosen = bytes.fromhex(pool["commands"][0])
    assert len(chosen)==len(human)==160
    matches = [chosen[i:i+16]==human[i:i+16] for i in range(0,160,16)]
    return dict(any32=int(hits.any()), endpoint_selected=int(hits[np.argmin(pool["costs"])]),
                trajectory_selected=int(hits[np.argmin(pool["trajectory_costs"])]),
                hits=int(hits.sum()), deterministic=int(hits[0]),
                matched_first6=sum(matches[:6]), matched_final4=sum(matches[6:]))


def evaluate(out, workers, seen_windows=None):
    checkpoint=out/"policy.pt"
    tracking=read(out/"mlflow.json")
    done=read(out/"done.json")
    assert done["step"]==20000
    old=read(out/"evaluation.json")
    ck=torch.load(checkpoint,weights_only=True,map_location="cpu")
    client=mlflow.MlflowClient(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    run=client.get_run(tracking["run_id"])
    assert run.info.status=="FINISHED" and run.data.params["source"]=="human-play"
    assert int(run.data.params["evaluation_checkpoint_step"])==old["checkpoint_step"]==ck["step"]
    assert run.data.params["proposal_count"]=="32" and run.data.params["temperature"]=="1"
    dest=out/("seen_window_goal_ablation" if seen_windows else "goal_action_ablation")
    with checkpoint.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    identity=dict(version=1,run_id=run.info.run_id,checkpoint_sha256=digest,checkpoint_step=ck["step"],
                  temperature=1,candidates=32,seed=718,scoring_goal="masked",per_map_sessions=2)
    if seen_windows:
        identity["seen_windows_sha256"]=hashlib.sha256(seen_windows.read_bytes()).hexdigest()
        seen=read(seen_windows)
        assert seen["through_update"]<=ck["step"]
    directory=dest/f"{run.info.run_id}_{digest}"
    model=make_policy(ck["vocab"], sensors=True, generator_type=ck["generator_type"]).eval()
    model.load_state_dict(ck["model"])
    ctx=renderer_context(ROOT,dsda=TARGET/"dsda-probe")
    first={r["id"] for r in map(json.loads,(ROOT/"training_uv_max.jsonl").read_text().splitlines())
           if r.get("segment_index",0)==0}
    rows={(r["split"],r["session"],r["demo_sha256"]):r for r in read(out/"manifest.json") if r["id"] in first}
    old_test={(r["map"],r["session"],r["start"]):r for r in old["trials"]}
    assert len(old_test)==old["cases"]==54
    def session(job):
        split, (level,sid,_,command,movie)=job
        row=rows[split,sid,command["demo_sha256"]]
        assert row["split"]==split and row["level"]==level and row["source"]=="human-play"
        results=[]
        with TemporaryDirectory() as tmp:
            fork=ReplayFork(ctx,Path(tmp),command,movie)
            ticks=seen["ticks"][row["id"]] if seen_windows else np.linspace(20,row["frames"]-49,5).astype(int)[1:-1]
            for tick in ticks:
                t=int(tick)
                key=(level,sid,t)
                original=old_test[key] if split=="test" else None
                casefile=directory/split/f"{level}_{sid}_{t}.json"
                if casefile.exists():
                    r=read(casefile)
                    assert r["identity"]==identity and (r["map"],r["session"],r["start"])==key and r["split"]==split
                    results.append(r)
                    continue
                frames,actions=sample_window(row["id"],t)
                frames[4:-4]=0
                cut=(t+movie["outgoing_command_offset"])*4
                prefix=fork.original[:cut]
                moves=actions[4:].reshape(40,4)
                human=native_to_wire(moves[:,:3],moves[:,3])
                assert human==fork.original[cut:cut+160]
                before,target=execute(fork,prefix,human,fork.original[cut+160:cut+168])
                assert before["map"]==target["map"]==command["start_map"]
                cache={}
                def outcome(wirehex):
                    if wirehex not in cache:
                        start,end=execute(fork,prefix,bytes.fromhex(wirehex))
                        assert start==before
                        cache[wirehex]=endpoint(end,target)
                    return cache[wirehex]

                controls=[outcome(bytes(160).hex()),outcome(human.hex())]
                assert controls[-1]["reached"] and controls[-1]["distance"]==0
                pools={}
                seed=int(sid[:8],16)+t
                for name in ("masked","enabled"):
                    if name=="masked" and original is not None:
                        assert controls==original["outcomes"][-2:]
                        pool={k:original[k] for k in ("commands","costs","trajectory_costs")}
                        pool["outcomes"]=original["outcomes"][:32]
                        for cmd,result in zip(pool["commands"],pool["outcomes"],strict=True):
                            if cmd in cache: assert cache[cmd]==result
                            cache[cmd]=result
                    else:
                        pool=arm(model,frames,actions,seed,name=="enabled")
                        pool["outcomes"]=[outcome(w) for w in pool["commands"]]
                    pool["scores"]=arm_scores(pool,human)
                    pools[name]=pool
                r=dict(identity=identity,map=level,session=sid,start=t,split=split,segment=row["id"],
                       human_wire=human.hex(),controls=controls,pools=pools)
                write(casefile,r)
                results.append(r)
        return results

    splits=("train",) if seen_windows else ("train","test")
    jobs=[(split,c) for split in splits for c in select_cases(ROOT,split,2,718,40) if c[0] in LEVELS]
    assert len(jobs)==18*len(splits)
    results=[]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for group in executor.map(session,jobs):
            results.extend(group)
            if len(results)%18==0:print(out.name,len(results),f"/{len(jobs)*3}",flush=True)
    counts={}; paired={}
    for split in splits:
        cases=[r for r in results if r["split"]==split]
        keys={(r["map"],r["session"],r["start"]) for r in cases}
        assert len(keys)==len(cases)==54 and set(Counter(x[0] for x in keys).values())=={6}
        if split=="test":assert keys==old_test.keys()
        counts[split]={};paired[split]={}
        for name in ("masked","enabled"):
            scores=[r["pools"][name]["scores"] for r in cases]
            counts[split][name]={k:sum(r[k] for r in scores) for k in scores[0]}
            for k,v in counts[split][name].items():
                client.log_metric(run.info.run_id,f"{dest.name}_{split}_{name}_{k}_count" if seen_windows else f"goal_ablation_{split}_{name}_{k}_count",v,step=ck["step"])
        for k in ("any32","endpoint_selected","trajectory_selected"):
            differences=[r["pools"]["enabled"]["scores"][k]-r["pools"]["masked"]["scores"][k] for r in cases]
            paired[split][k]=dict(gained=differences.count(1),lost=differences.count(-1))
    summary=dict(identity=identity,split_cases=54,total_candidates_per_split=1728,
                 deterministic_leading_blocks_per_split=324,deterministic_final_blocks_per_split=216,
                 masked_test_reused=not bool(seen_windows),case_directory=str(directory),counts=counts,enabled_vs_masked=paired)
    write(dest/"summary.json",summary)
    client.set_tag(run.info.run_id,dest.name+"_path",str(dest/"summary.json"))
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=("idm","history","both"),default="both")
    parser.add_argument("--workers",type=int,choices=range(1,7),default=6)
    parser.add_argument("--seen-windows",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    for name, suffix in (("idm","_diffusion"),("history","_history_diffusion")):
        if args.model in ("both",name):
            out=SENSOR_OUT.with_name(SENSOR_OUT.name+suffix)
            with exclusive(out/("seen_window_goal_ablation" if args.seen_windows else "goal_action_ablation")/"eval.lock"):
                evaluate(out,args.workers,args.seen_windows)
