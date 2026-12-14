"""Compare ten closed-loop decisions and the same model's first open-loop plan."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import numpy as np
import torch

from replay import executed
from e1_fixed10 import HumanWM, OUT as BASE, REPLAN_OUT as OUT, sample_window, LEVELS
from e1_fixed10_eval import endpoint
from runtime import write
from endpoint_probe import TARGET, execute
from replay import ROOT, ReplayFork, renderer_context, native_to_wire, select_cases
from replay import recent


def evaluate(rows, *, scoring="endpoint", comparison_dir=None, interval=1, run_dir=OUT):
    if interval not in (1,5):
        raise ValueError("Unsupported execution interval")
    dest=run_dir if comparison_dir is None else comparison_dir
    ck=torch.load(run_dir/"policy.pt",map_location="cpu",weights_only=True)
    model=HumanWM(ck["vocab"],remaining_conditioned=True).eval()
    model.load_state_dict(ck["model"])
    base=json.loads((BASE/"evaluation.json").read_text())
    stock_ctx=renderer_context(ROOT)
    probe_ctx=renderer_context(ROOT,dsda=TARGET/"dsda-probe")
    first={r["id"] for r in map(json.loads,(ROOT/"training_uv_max.jsonl").read_text().splitlines())
           if r.get("segment_index",0)==0}
    segments={(r["session"],r["demo_sha256"]):r for r in rows if r["id"] in first}

    def session(case):
        level,sid,_,command,movie=case
        row=segments[sid,command["demo_sha256"]]
        trials=[]
        with TemporaryDirectory() as temp:
            work=Path(temp)
            for name in ("render","score"):
                (work/name).mkdir()
            game=ReplayFork(stock_ctx,work/"render",command,movie)
            probe=ReplayFork(probe_ctx,work/"score",command,movie)
            for old in base["trials"]:
                if old["session"]!=sid: continue
                assert old["map"]==level
                t=old["start"]
                rgb,a=sample_window(row["id"],t)
                cut=4*(t+movie["outgoing_command_offset"])
                prefix=game.original[:cut]
                truth=a[4:].reshape(40,4)
                human=native_to_wire(truth[:,:3],truth[:,3])
                assert human==game.original[cut:cut+160]
                start,target=execute(probe,prefix,human,game.original[cut+160:cut+168])
                frames=recent(game,prefix,13)[::4]
                rgb[:4]=torch.stack(frames).numpy()
                rgb[4:-4]=0
                a[4:]=0
                goal=rgb[-4:].copy()
                sent=b""
                decisions=[]
                for h in range(10,0,-interval):
                    assert np.array_equal(rgb[-4:],goal)
                    seed=int(sid[:8],16)+t+(10-h)*2**32
                    cmds,cost=model.propose(torch.from_numpy(rgb)[None],torch.from_numpy(a)[None],
                                            torch.Generator().manual_seed(seed),count=32,temperature=1,h=h,
                                            scoring=scoring)
                    choice=int(cost.argmin())
                    cmd=cmds[choice].numpy().reshape(4*h,4)
                    wire=native_to_wire(cmd[:,:3],cmd[:,3])
                    if h==10:
                        initial=wire
                    block=wire[:16*interval]
                    sent+=block
                    decisions.append(dict(remaining=h,selected=choice,cost=cost.tolist(),block=block.hex()))
                    if h>interval and interval==5:
                        rgb[:4]=torch.stack(recent(game,prefix+sent,13)[::4]).numpy()
                        a[:4]=np.stack([executed(block[i:i+16]) for i in range(len(block)-64,len(block),16)])
                    elif h>interval:
                        rgb[:3]=rgb[1:4].copy()
                        rgb[3]=recent(game,prefix+sent,1)[0].numpy()
                        a[:3]=a[1:4].copy()
                        a[3]=executed(block)
                outcomes={}
                for arm,wire in (("open",initial),("replan",sent),("human",human)):
                    assert len(wire)==160
                    shared,end=execute(probe,prefix,wire)
                    assert shared==start
                    outcomes[arm]=endpoint(end,target)
                assert outcomes["human"]["distance"]==0 and outcomes["human"]["reached"]
                trials.append(dict(map=level,session=sid,start=t,open_wire=initial.hex(),
                                   closed_wire=sent.hex(),decisions=decisions,outcomes=outcomes))
        write(dest/"eval_cases"/f"{sid}.json",trials)
        return trials

    cases=[c for c in select_cases(ROOT,"test",2,718,40) if c[0] in LEVELS]
    with ThreadPoolExecutor(max_workers=5) as pool:
        trials=[r for group in pool.map(session,cases) for r in group]
    assert len(trials)==54 and {(r["session"],r["start"]) for r in trials}=={
        (r["session"],r["start"]) for r in base["trials"]}
    metrics={f"test_{arm}_{level}":float(np.mean([r["outcomes"][arm]["reached"] for r in trials
             if level=="all" or r["map"]==level])) for arm in ("open","replan","human") for level in ["all",*sorted(LEVELS)]}
    write(dest/"evaluation.json",dict(step=ck["step"],scoring=scoring,interval=interval,cases=54,metrics=metrics,trials=trials))
    if comparison_dir is None:
        mlflow.log_param("evaluation_checkpoint_step",ck["step"])
        mlflow.set_tags(dict(evaluation_path=str(dest/"evaluation.json"),checkpoint_path=str(run_dir/"policy.pt")))
    return metrics
