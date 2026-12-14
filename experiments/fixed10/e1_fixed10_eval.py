"""Paired gameplay test on held-out E1 demo prefixes, using native commands."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import mlflow

from e1_fixed10 import OUT, SENSOR_OUT, make_policy, LEVELS, sample_window
from runtime import write
from replay import ROOT, ReplayFork, renderer_context, native_to_wire, select_cases
from endpoint_probe import execute, TARGET


def endpoint(state,target):
    distance = np.linalg.norm([state[k]-target[k] for k in ("x","y","z")])/65536
    yaw = abs((state["yaw"]-target["yaw"]+2**31)%2**32-2**31)*360/2**32
    same_map = all(state[k]==target[k] for k in ("episode","map"))
    return dict(distance=float(distance),heading=float(yaw),reached=bool(same_map and distance<=36 and yaw<=15))


def evaluate(rows, *, sensors=False, run_dir=None):
    out = run_dir or (SENSOR_OUT if sensors else OUT)
    count = 32 if sensors else 8
    sampler = sample_window
    if sensors:
        from e1_fixed10_sensors import sample_window as sampler
    ck=torch.load(out/"policy.pt",map_location="cpu",weights_only=True)
    model=make_policy(ck["vocab"],sensors=sensors,generator_type=ck.get("generator_type","transformer")).eval()
    model.load_state_dict(ck["model"])
    ctx=renderer_context(ROOT,dsda=TARGET/"dsda-probe")
    first={r["id"] for r in map(json.loads,(ROOT/"training_uv_max.jsonl").read_text().splitlines())
           if r.get("segment_index",0)==0}
    segments={(r["session"],r["demo_sha256"]):r for r in rows if r["id"] in first}
    def replay_case(case):
        level,sid,_,command,movie = case
        trials = []
        row=segments[sid,command["demo_sha256"]]
        with TemporaryDirectory() as tmp:
            fork=ReplayFork(ctx,Path(tmp),command,movie)
            for t in np.linspace(20,row["frames"]-49,5).astype(int)[1:-1]:
                rgb,actions=sampler(row["id"],int(t))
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
                inputs = (torch.from_numpy(rgb)[None], torch.from_numpy(actions)[None])
                cmds,cost,trajectory=model.propose(*inputs,torch.Generator().manual_seed(seed),scoring="both")
                if sensors:
                    # Same nested sampling schedule as the original open-loop K32 benchmark.
                    extra,ec,et=model.propose(*inputs,torch.Generator().manual_seed(seed+2**32),
                                              count=25,scoring="both")
                    cmds=torch.cat((cmds,extra[1:]))
                    cost=torch.cat((cost,ec[1:]))
                    trajectory=torch.cat((trajectory,et[1:]))
                wires=[]
                for cmd in cmds.numpy().reshape(count,40,4):
                    wires.append(native_to_wire(cmd[:,:3],cmd[:,3]))
                outcomes=[]
                for wire in [*wires,bytes(160),human]:
                    shared,state=execute(fork,prefix,wire)
                    assert shared==before
                    outcomes.append(endpoint(state,target))
                assert outcomes[-1]["reached"] and outcomes[-1]["distance"]==0
                trials.append(dict(map=level,session=sid,start=int(t),costs=cost.tolist(),
                                   trajectory_costs=trajectory.tolist(),commands=[w.hex() for w in wires],outcomes=outcomes,selected=int(cost.argmin())))
        return trials

    cases = [c for c in select_cases(ROOT,"test",2,718,40) if c[0] in LEVELS]
    trials = []
    with ThreadPoolExecutor(max_workers=6 if sensors else 1) as pool:
        for results in pool.map(replay_case,cases):
            trials.extend(results)
            write(out/"evaluation_partial.json",trials)
    assert set(r["map"] for r in trials)==LEVELS
    if sensors:
        baseline_path = OUT / "evaluation.json"
        if not baseline_path.is_file():
            baseline_path = Path(__file__).parent / "reference/evaluation.json"
        baseline = json.loads(baseline_path.read_text())["trials"]
        assert len(trials)==54 and [(r["map"],r["session"],r["start"]) for r in trials]==[(r["map"],r["session"],r["start"]) for r in baseline]
    metrics={}
    for group in ["all",*sorted(LEVELS)]:
        rs=[r for r in trials if group=="all" or r["map"]==group]
        for name,fn in dict(dynamics=lambda r:r["outcomes"][r["selected"]]["reached"],
                            single=lambda r:r["outcomes"][0]["reached"],
                            any8=lambda r:any(o["reached"] for o in r["outcomes"][:8]),
                            uniform_expected=lambda r:np.mean([o["reached"] for o in r["outcomes"][:count]]),
                            noop=lambda r:r["outcomes"][-2]["reached"],
                            human=lambda r:r["outcomes"][-1]["reached"]).items():
            metrics[f"test_{group}_{name}"]=float(np.mean([fn(r) for r in rs]))
        if sensors:
            metrics[f"test_{group}_any32"]=float(np.mean([any(o["reached"] for o in r["outcomes"][:count]) for r in rs]))
            metrics[f"test_{group}_trajectory_selected"]=float(np.mean([r["outcomes"][np.argmin(r["trajectory_costs"])]["reached"] for r in rs]))
    write(out/"evaluation.json",dict(checkpoint_step=ck["step"],cases=len(trials),metrics=metrics,trials=trials))
    if mlflow.active_run():
        mlflow.log_params(dict(evaluation_checkpoint_step=ck["step"],evaluation_cases=len(trials),
                               temperature=1,proposal_count=count,position_tolerance=36,heading_tolerance=15))
        mlflow.set_tags({"evaluation_path":str(out/"evaluation.json"),"checkpoint_path":str(out/"policy.pt")})
    return metrics


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    rows = json.loads((OUT/"manifest.json").read_text())
    print(evaluate([row for row in rows if row["split"]=="test"]))
