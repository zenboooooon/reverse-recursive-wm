"""Replan once on the four executed decisions, reusing the original ten-decision image goal."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import os
import mlflow
import numpy as np
import torch

from replay import executed
from e1_fixed10 import LEVELS, SENSOR_OUT, make_policy, normalize
from e1_fixed10_branches import capture, context
from e1_fixed10_compare_sampling import K, load_run
from e1_fixed10_eval import endpoint
from e1_fixed10_sample256 import masked_endpoints, read, sample_latent_blocks
import e1_fixed10_sensors as sensors
from runtime import exclusive, write
from endpoint_probe import TARGET, execute
from replay import ROOT, ReplayFork, native_to_wire, renderer_context, select_cases


@torch.inference_mode()
def current_after_four(model, frames, wire):
    if frames.shape != (4,5,192,192) or len(wire) != 64:
        raise ValueError("Expected four executed decisions and four resulting RGB/depth/mask frames")
    commands = np.stack([executed(wire[i:i+16]) for i in range(0,64,16)])
    return model.encoder(torch.from_numpy(frames)[None], normalize(torch.from_numpy(commands)[None]),
                         torch.ones((1,4), dtype=torch.bool)).float()


def draw(model, current, goal, sid, tick):
    wires, _, _, scores = sample_latent_blocks(model, current, goal, sid, tick, 0.05,
                                                temperature=1., score_start=True)
    if len(wires)!=K or len(scores)!=K or not np.isfinite(scores).all():
        raise ValueError("Invalid candidate pool")
    return wires, scores, int(np.argmin(scores))


def evaluate(workers):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    run=SENSOR_OUT.with_name(SENSOR_OUT.name+"_start_reconstruction_transformer")
    base=run/"sampling_t1_k256_repulsion_0.05"
    dest=run/"replan_after4_t1_k256_repulsion_0.05"
    base_id, reference=load_run(base)
    tracking=read(run/"mlflow.json")
    with (run/"policy.pt").open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    ck=torch.load(run/"policy.pt",map_location="cpu",weights_only=True)
    assert (base_id["checkpoint_sha256"],base_id["checkpoint_step"],base_id["run_id"]) == (
        digest,ck["step"],tracking["run_id"])
    assert (base_id["temperature"],base_id["repulsion_strength"],base_id["goal_actions"])==(1.,0.05,False)
    identity=dict(reference=base_id, protocol="one-replan-fixed10-v1",execute_decisions=[4,6],
                  model_horizons=[10,10],candidates_per_plan=K,selection="minimum_start_reconstruction_mse",
                  second_seed_tick_offset=16, goal="reuse_original_masked_latent",split="heldout")
    model=make_policy(ck["vocab"],sensors=True,generator_type=ck["generator_type"]).eval()
    model.load_state_dict(ck["model"])
    games={(level,sid):(demo,movie) for level,sid,_,demo,movie in select_cases(ROOT,"test",2,718,40)
           if level in LEVELS}
    render_ctx=context()
    probe_ctx=renderer_context(ROOT,dsda=TARGET/"dsda-probe")

    def case(key):
        level,sid,t=key
        ref=reference[key]
        file=dest/"cases"/f"{level}_{sid}_{t}.json"
        if file.is_file():
            saved=read(file)
            assert saved["identity"]==identity and (saved["map"],saved["session"],saved["start"])==key
            assert len(saved["second_outcomes"])==len(saved["second_scores"])==K
            return saved
        demo,movie=games[level,sid]
        assert movie["outgoing_command_offset"]==2
        frames,actions=sensors.sample_window(ref["segment"],t)
        human=actions[4:].reshape(40,4)
        human=native_to_wire(human[:,:3],human[:,3])
        current,goal=masked_endpoints(model,frames,actions)
        goal_digest=hashlib.sha256(goal.numpy().tobytes()).hexdigest()
        first,scores,i=draw(model,current,goal,sid,t)
        assert first==ref["commands"] and i==int(np.argmin(ref["start_reconstruction_costs"]))
        np.testing.assert_allclose(scores,ref["start_reconstruction_costs"],rtol=1e-6,atol=1e-8)
        full=bytes.fromhex(first[i])
        block=full[:64]
        with TemporaryDirectory() as tmp:
            work=Path(tmp)
            (work/"render").mkdir()
            (work/"probe").mkdir()
            render=ReplayFork(render_ctx,work/"render",demo,movie)
            probe=ReplayFork(probe_ctx,work/"probe",demo,movie)
            (render.folder/"fork.cfg").write_text(render_ctx.cfg)
            assert render.original==probe.original
            cut=(t+2)*4
            prefix=render.original[:cut]
            assert render.original[cut:cut+160]==human
            before,target=execute(probe,prefix,human,render.original[cut+160:cut+168])
            check,end=execute(probe,prefix,full)
            open_result=endpoint(end,target)
            assert check==before and open_result==ref["outcomes"][i]
            check,mid=execute(probe,prefix,block)
            assert check==before
            expected=[sensors.bank(ref["segment"])[j][3:,24:171] for j in range(t-12,t+1,4)]
            observed=capture(render,t,block,demo["start_map"],expected)
            if observed is None:
                raise RuntimeError(f"Missing measured fourth-decision observation at {key}")
            future,_=observed
            # Engine endpoint markers count consumed ticcmds. Look them up by
            # that clock rather than by the zero-based video-frame index.
            ghost=np.fromfile(render.folder/"fork.gst",dtype="<i4",offset=8).reshape(-1,9)
            for state in (before,mid):
                pose,=ghost[(ghost[:,8]==state["consumed"]) & (ghost[:,6]==state["map"])]
                assert tuple(map(int,pose[:3]))==(state["x"],state["y"],state["z"])
                assert int(pose[3])%2**32==state["yaw"]%2**32
            updated=current_after_four(model,future,block)
            second,second_scores,j=draw(model,updated,goal,sid,t+16)
            assert hashlib.sha256(goal.numpy().tobytes()).hexdigest()==goal_digest
            suffixes=[bytes.fromhex(w)[:96] for w in second]
            outcomes={}
            for suffix in dict.fromkeys(suffixes):
                check,end=execute(probe,prefix+block,suffix)
                assert check==mid
                outcomes[suffix]=endpoint(end,target)
            selected_wire=block+suffixes[j]
            assert len(selected_wire)==160
            check,end=execute(probe,prefix,selected_wire)
            assert check==before and endpoint(end,target)==outcomes[suffixes[j]]
        record=dict(identity=identity,map=level,session=sid,start=t,segment=ref["segment"],goal_sha256=goal_digest,
                    first_index=i,first_score=scores[i],first_plan=full.hex(),executed_prefix=block.hex(),
                    midpoint=mid,midpoint_outcome=endpoint(mid,target),first_any=any(x["reached"] for x in ref["outcomes"]),
                    first_hits=sum(x["reached"] for x in ref["outcomes"]),open=open_result,second_index=j,
                    second_plans=second,second_scores=second_scores,second_outcomes=[outcomes[s] for s in suffixes],
                    selected_wire=selected_wire.hex(),replanned=outcomes[suffixes[j]])
        write(file,record)
        return record

    with exclusive(dest/"eval.lock"):
        rows=[]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs=[pool.submit(case,key) for key in sorted(reference)]
            for job in as_completed(jobs):
                rows.append(job.result())
                if len(rows)%9==0:
                    print(f"{len(rows)}/{len(reference)} starts",flush=True)
        assert len(rows)==54
        rows.sort(key=lambda r:(r["map"],r["session"],r["start"]))
        stats={}
        for name in ("open","replanned"):
            stats[name]=dict(selected=sum(r[name]["reached"] for r in rows),
                             median_distance=float(np.median([r[name]["distance"] for r in rows])),
                             median_heading=float(np.median([r[name]["heading"] for r in rows])))
        stats["open"].update(any=sum(r["first_any"] for r in rows),hits=sum(r["first_hits"] for r in rows))
        stats["replanned"].update(any=sum(any(v["reached"] for v in r["second_outcomes"]) for r in rows),
                                  hits=sum(v["reached"] for r in rows for v in r["second_outcomes"]))
        stats["gained"]=sum(r["replanned"]["reached"] and not r["open"]["reached"] for r in rows)
        stats["lost"]=sum(r["open"]["reached"] and not r["replanned"]["reached"] for r in rows)
        write(dest/"summary.json",dict(identity=identity,cases=len(rows),totals=stats,
                                       case_directory=str(dest/"cases")))
    print(stats,flush=True)
    client=mlflow.MlflowClient(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    for metric,value in stats["replanned"].items():
        client.log_metric(tracking["run_id"],"heldout_replan4_start_mse_k256_"+metric,value,step=ck["step"])
    client.set_tag(tracking["run_id"],"replan_after4_report",str(dest/"summary.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=6,choices=range(1,19))
    evaluate(parser.parse_args().workers)
