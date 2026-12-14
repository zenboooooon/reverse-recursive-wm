"""Nested masked-goal benchmark at K=32,64,128,256 for frozen E1 policies."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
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

SIZES=(32,64,128,256)
TRANSFORMERS=("transformer","overlap-transformer","start-reconstruction-transformer")


def read(path):
    return json.loads(path.read_text())


def key(r):
    return r["map"],r["session"],r["start"]


def transformer_heldout(out, demos, step):
    """Use the Transformer run's original paired 32 draws and original human goals."""
    original=read(out/"evaluation.json")
    assert original["checkpoint_step"]==step and original["cases"]==len(original["trials"])==54
    first={r["id"] for r in map(json.loads,(ROOT/"training_uv_max.jsonl").read_text().splitlines())
           if r.get("segment_index",0)==0}
    manifest=read(out/"manifest.json")
    assert all(r["source"]=="human-play" for r in manifest)
    segments={(r["session"],r["demo_sha256"]):r for r in manifest if r["id"] in first and r["split"]=="test"}
    records=[]
    for trial in original["trials"]:
        level,sid,t=key(trial)
        demo,_=demos[level,sid]
        segment=segments[sid,demo["demo_sha256"]]
        assert segment["level"]==level and len(trial["outcomes"])==34
        pool={field:trial[field] for field in ("commands","costs","trajectory_costs")}
        pool["outcomes"]=trial["outcomes"][:32]
        assert all(len(v)==32 for v in pool.values())
        records.append(dict(map=level,session=sid,start=t,segment=segment["id"],
                            controls=trial["outcomes"][-2:],pools={"masked":pool}))
    return records


@torch.inference_mode()
def masked_endpoints(model,frames,actions):
    frames[4:-4]=0
    actions[4:]=0
    states,goal=model.encode(torch.from_numpy(frames)[None],torch.from_numpy(actions)[None])
    return states[:,0],goal


def sample_blocks(model,frames,actions,session,tick,repulsion_strength,*,include_initial=False,temperature=1.,score_start=False):
    current,goal=masked_endpoints(model,frames,actions)
    return sample_latent_blocks(model,current,goal,session,tick,repulsion_strength,include_initial=include_initial,
                                temperature=temperature,score_start=score_start)


@torch.inference_mode()
def sample_latent_blocks(model,current,goal,session,tick,repulsion_strength,*,include_initial=False,temperature=1.,score_start=False):
    wires=[]; costs=[]; path_costs=[]
    start_costs=[]
    seeds=[int.from_bytes(hashlib.sha256(f"e1-k256-v2/{session}/{tick}/{block}".encode()).digest()[:4],"little")
           for block in range(7)]
    assert len(set(seeds+[int(session[:8],16)+tick & 0xffffffff]))==8
    # The baseline already has the first 32. For guidance regenerate those two
    # draws as well, preserving the baseline random streams and the one center.
    blocks=[]
    options={}
    if repulsion_strength or include_initial or score_start or temperature != 1:
        initial_seed=int(session[:8],16)+tick
        blocks.extend(((initial_seed,8,0),(initial_seed+2**32,25,1)))
    if repulsion_strength:
        options["repulsion_strength"]=repulsion_strength
    blocks.extend((seed,33,1) for seed in seeds)
    distinct_blocks=set()
    for seed,count,start in blocks:
        rng=torch.Generator().manual_seed(seed)
        scores=model.propose_from_latents(current,goal,rng,count=count,temperature=temperature,
                                          scoring="both_with_start" if score_start else "both",**options)
        cmds,ec,tc=scores[:3]
        if score_start:
            start_costs.extend(scores[3][start:].tolist())
        chunk=tuple(native_to_wire(v[:,:3],v[:,3]).hex() for v in cmds[start:].numpy().reshape(-1,40,4))
        if temperature == 1 and chunk in distinct_blocks:raise RuntimeError("Repeated entire stochastic command block")
        distinct_blocks.add(chunk)
        wires.extend(chunk)
        costs.extend(ec[start:].tolist())
        path_costs.extend(tc[start:].tolist())
    return (wires,costs,path_costs,start_costs) if score_start else (wires,costs,path_costs)


def summarize(records,sizes=SIZES):
    summary={}
    for k in sizes:
        items=[]
        for r in records:
            hits=np.array([o["reached"] for o in r["outcomes"][:k]])
            items.append(dict(any=int(hits.any()),hits=int(hits.sum()),
                              endpoint=int(hits[np.argmin(r["costs"][:k])]),
                              trajectory=int(hits[np.argmin(r["trajectory_costs"][:k])])))
            if "start_reconstruction_costs" in r:
                items[-1]["start_reconstruction"]=int(hits[np.argmin(r["start_reconstruction_costs"][:k])])
        summary[k]={n:sum(s[n] for s in items) for n in items[0]}
        if k==32:
            first=items
        else:
            summary[k]["vs32"]={n:dict(gained=sum(row[n]>base[n] for row,base in zip(items,first)),
                                      lost=sum(row[n]<base[n] for row,base in zip(items,first)))
                                for n in ("any","endpoint","trajectory")}
    return summary


def evaluate(out,split,workers,repulsion_strength=0.,temperature=1., *, log_mlflow=True):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected a positive sampling temperature")
    source_split="test" if split=="heldout" else "train"
    ckfile=out/"policy.pt"
    with ckfile.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    ck=torch.load(ckfile,map_location="cpu",weights_only=True)
    run_id=read(out/"mlflow.json")["run_id"]
    generator_type=ck.get("generator_type","transformer")
    score_start=generator_type=="start-reconstruction-transformer"
    reuse_first32=temperature==1 and not repulsion_strength and not score_start
    ctx=renderer_context(ROOT,dsda=TARGET/"dsda-probe")
    cases={(level,sid):(demo,movie) for level,sid,_,demo,movie in select_cases(ROOT,source_split,2,718,40) if level in LEVELS}
    assert len(cases)==18
    if generator_type in TRANSFORMERS:
        if split!="heldout":
            raise ValueError("The original Transformer benchmark contains held-out starts only")
        prior_cases=transformer_heldout(out,cases,ck["step"])
    else:
        source="seen_window_goal_ablation" if split=="train-exact" else "goal_action_ablation"
        prior=read(out/source/"summary.json")
        prior_cases=[read(f) for f in (Path(prior["case_directory"])/source_split).glob("*.json")]
        ident=prior["identity"]
        assert (ident["run_id"],ident["checkpoint_sha256"],ident["checkpoint_step"])==(run_id,digest,ck["step"])
        assert ident["scoring_goal"]=="masked"
        assert all(r["identity"]==ident and r["split"]==source_split for r in prior_cases)
    old={key(r):r for r in prior_cases}
    assert len(old)==len(prior_cases)==54
    if split=="heldout":
        for ev in read(out/"evaluation.json")["trials"]:
            pool=old[key(ev)]["pools"]["masked"]
            assert all(pool[k]==ev[k] for k in ("commands","costs","trajectory_costs"))
            assert pool["outcomes"]==ev["outcomes"][:32] and old[key(ev)]["controls"]==ev["outcomes"][-2:]
    model=make_policy(ck["vocab"],sensors=True,generator_type=generator_type).eval()
    model.load_state_dict(ck["model"])
    base=out/f"sampling_t{temperature:g}_k256"
    identity=dict(protocol="masked-32-plus-7x32-sha256seeds-v2",run_id=run_id,checkpoint_sha256=digest,
                  checkpoint_step=ck["step"],goal_actions=False,temperature=temperature,seed=718)
    metric_prefix="nested_v2"
    if repulsion_strength:
        assert generator_type in (*TRANSFORMERS,"history-diffusion")
        base=base.with_name(f"{base.name}_repulsion_{repulsion_strength:g}")
        identity.update(protocol=identity["protocol"]+"-action-repulsion-v1",repulsion_strength=repulsion_strength)
        metric_prefix=f"action_repulsion_{repulsion_strength:g}_v1"
    if temperature != 1:
        metric_prefix+=f"_t{temperature:g}"
    dest=base if split=="heldout" else base/split
    def case(r):
        level,sid,t=key(r)
        path=dest/"cases"/f"{level}_{sid}_{t}.json"
        reuse=base/"train-video"/"cases"/path.name
        p=r["pools"]["masked"]
        def verify(record):
            assert record["identity"]==identity and key(record)==key(r) and record["controls"]==r["controls"]
            for field in ("costs","trajectory_costs","outcomes","commands"):
                assert len(record[field])==256
                if reuse_first32:
                    assert record[field][:32]==p[field]
            assert record["commands"][0]==p["commands"][0] and record["outcomes"][0]==p["outcomes"][0]
            assert np.isfinite(record["trajectory_costs"]).all() and np.isfinite(record["costs"]).all()
            if score_start:
                assert len(record["start_reconstruction_costs"])==256 and np.isfinite(record["start_reconstruction_costs"]).all()
        if path.exists() or (split=="train-exact" and reuse.exists()):
            prev=read(path if path.exists() else reuse)
            verify(prev)
            if not path.exists():
                write(path,prev)
            return prev
        with TemporaryDirectory() as tmp:
            demo,movie=cases[level,sid]
            fork=ReplayFork(ctx,Path(tmp),demo,movie)
            frames,actions=sample_window(r["segment"],t)
            cut=(t+movie["outgoing_command_offset"])*4
            prefix=fork.original[:cut]
            moves=actions[4:].reshape(40,4)
            human=native_to_wire(moves[:,:3],moves[:,3])
            assert human==fork.original[cut:cut+160]
            if "human_wire" in r:
                assert human.hex()==r["human_wire"]
            before,target=execute(fork,prefix,human,fork.original[cut+160:cut+168])
            assert before["map"]==target["map"]==demo["start_map"]
            def roll(wire):
                start,end=execute(fork,prefix,bytes.fromhex(wire))
                assert start==before
                return endpoint(end,target)
            controls=[roll(bytes(160).hex()),roll(human.hex())]
            assert controls==r["controls"] and controls[1]["reached"] and controls[1]["distance"]==0
            cache={bytes(160).hex():controls[0],human.hex():controls[1]}
            for w,v in zip(p["commands"],p["outcomes"],strict=True):
                if w in cache:assert v==cache[w]
                cache[w]=v
            scores=sample_blocks(model,frames,actions,sid,t,repulsion_strength,temperature=temperature,score_start=score_start)
            wires,ec,tc=scores[:3]
            if reuse_first32:
                wires=p["commands"]+wires
                ec=p["costs"]+ec
                tc=p["trajectory_costs"]+tc
            assert len(wires)==256
            for w in wires:
                if w not in cache:cache[w]=roll(w)
            record=dict(identity=identity,map=level,session=sid,start=t,segment=r["segment"],controls=controls,
                        commands=wires,costs=ec,trajectory_costs=tc,outcomes=[cache[w] for w in wires])
            if score_start:
                record["start_reconstruction_costs"]=scores[3]
            verify(record)
            write(path,record)
            return record
    with exclusive(dest/"eval.lock"):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tasks=[pool.submit(case,r) for r in sorted(prior_cases,key=key)]
            records=[]
            for f in as_completed(tasks):
                records.append(f.result())
                if len(records)%9==0:print(out.name,split,len(records),"/54",flush=True)
        records.sort(key=key)
        counts=summarize(records)
        if reuse_first32:
            reference=summarize([r["pools"]["masked"] for r in prior_cases],sizes=(32,))
            assert counts[32]==reference[32]
        summary=dict(identity=identity,split=split,cases=len(records),counts=counts,case_directory=str(dest/"cases"))
        write(dest/"summary.json",summary)
        if log_mlflow:
            client=mlflow.MlflowClient(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
            for k,row in counts.items():
                for metric in ("any","hits","endpoint","trajectory",*(("start_reconstruction",) if score_start else ())):
                    client.log_metric(run_id,f"{metric_prefix}_k{k}_{split.replace('-','_')}_{metric}_count",row[metric],step=ck["step"])
        print(json.dumps(summary),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True,choices=("idm","history",*TRANSFORMERS))
    parser.add_argument("--splits",nargs="+",choices=("heldout","train-video","train-exact"))
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--temperature",type=float,default=1.)
    parser.add_argument("--repulsion-strength",type=float,default=0.,
                        help="Movement-readout repulsion for stochastic candidates; 0 uses the original sampler.")
    parser.add_argument("--no-mlflow", action="store_true", help="Write local results without logging to the original MLflow run.")
    args=parser.parse_args()
    if not 1<=args.workers<=18:parser.error("workers must be between 1 and 18")
    if not math.isfinite(args.repulsion_strength) or args.repulsion_strength<0:
        parser.error("repulsion strength must be finite and nonnegative")
    if args.repulsion_strength and args.model=="idm":
        parser.error("action-readout repulsion requires --model history or --model transformer")
    if args.splits is None:
        args.splits=["heldout"] if args.model in TRANSFORMERS else ["heldout","train-video","train-exact"]
    if args.model in TRANSFORMERS and args.splits!=["heldout"]:
        parser.error("the Transformer has saved reference trials for --splits heldout")
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision("high")
    suffix={"idm":"_diffusion","history":"_history_diffusion","transformer":"",
            "overlap-transformer":"_overlap_transformer","start-reconstruction-transformer":"_start_reconstruction_transformer"}[args.model]
    out=SENSOR_OUT.with_name(SENSOR_OUT.name+suffix)
    for split in args.splits:evaluate(out,split,args.workers,args.repulsion_strength,args.temperature,log_mlflow=not args.no_mlflow)
