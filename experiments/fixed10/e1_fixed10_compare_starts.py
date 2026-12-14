"""Paired real-game results and branch reuse for the three E1 fixed-horizon policies."""
from collections import Counter
import json

import os
import mlflow
import numpy as np

from e1_fixed10 import BATCH, EXPANDED_OUT, MIXED_OUT, SENSOR_OUT, STEPS
from e1_fixed10_branches import BRANCHES, SEED
from runtime import write


def read(path):
    return json.loads(path.read_text())


def reuse(starts):
    # Replay the stateless MixedWindows choices of the effective optimizer updates.
    counts=np.zeros((starts,BRANCHES),np.int32)
    for serial in range(1,BATCH*STEPS,2):
        rng=np.random.default_rng([SEED,serial])
        counts[rng.integers(starts),rng.integers(BRANCHES)] += 1
    return dict(starts=starts,branches=counts.size,total_presentations=int(counts.sum()),
                distinct_used=int(np.count_nonzero(counts)),mean=float(counts.mean()),
                median=float(np.median(counts)),p95=float(np.quantile(counts,.95)),maximum=int(counts.max()))


def scores(record):
    hits=np.array([o["reached"] for o in record["outcomes"][:32]])
    assert len(record["outcomes"])==34 and len(record["costs"])==len(record["trajectory_costs"])==32
    return dict(any32=int(hits.any()),trajectory=int(hits[np.argmin(record["trajectory_costs"])]),
                endpoint=int(hits[np.argmin(record["costs"])]),hits=int(hits.sum()),
                deterministic=int(hits[0]))


def compare(include_diffusion=False):
    arms={"human":SENSOR_OUT,"mixed_540":MIXED_OUT,"mixed_4320":EXPANDED_OUT}
    if include_diffusion:
        arms["diffusion_4320"]=EXPANDED_OUT.with_name(EXPANDED_OUT.name+"_diffusion")
    tables={}; steps={}; runs={}
    client=mlflow.MlflowClient(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    for name,out in arms.items():
        result=read(out/"evaluation.json")
        runs[name]=read(out/"mlflow.json")["run_id"]
        run=client.get_run(runs[name])
        assert run.info.status=="FINISHED" and run.data.params["temperature"]=="1" and run.data.params["proposal_count"]=="32"
        assert read(out/"done.json")["step"]==STEPS and result["cases"]==54
        steps[name]=result["checkpoint_step"]
        trials={(t["map"],t["session"],t["start"]):t for t in result["trials"]}
        assert len(trials)==54 and set(Counter(k[0] for k in trials).values())=={6}
        tables[name]=trials
    keys=tables["human"].keys()
    assert all(t.keys()==keys for t in tables.values())
    records=[]
    for key in keys:
        control=tables["human"][key]["outcomes"][-2:]
        assert all(t[key]["outcomes"][-2:]==control for t in tables.values()) and control[-1]["reached"]
        records.append(dict(map=key[0],session=key[1],start=key[2],**{n:scores(t[key]) for n,t in tables.items()}))
    totals={n:{k:sum(r[n][k] for r in records) for k in records[0][n]} for n in arms}
    paired={}
    comparisons=[("mixed_4320","human"),("mixed_4320","mixed_540")]
    if include_diffusion:
        comparisons.append(("diffusion_4320","mixed_4320"))
    for candidate,reference in comparisons:
        paired[f"{candidate}_vs_{reference}"]={
            k:dict(gained=sum(r[candidate][k]>r[reference][k] for r in records),
                   lost=sum(r[candidate][k]<r[reference][k] for r in records))
            for k in ("any32","trajectory","endpoint")}
    reuse_stats={n:reuse(int(client.get_run(runs[n]).data.params["branch_starts"])) for n in ("mixed_540","mixed_4320")}
    target="diffusion_4320" if include_diffusion else "mixed_4320"
    path=arms[target]/("generator_comparison.json" if include_diffusion else "three_way_comparison.json")
    report=dict(cases=54,temperature=1,candidates=32,updates=STEPS,run_ids=runs,checkpoint_steps=steps,
                branch_reuse=reuse_stats,totals=totals,paired=paired,trials=records)
    write(path,report)
    rid=runs[target]
    client.set_tag(rid,"comparison_path",str(path))
    for n in arms.keys()-{target}:
        client.set_tag(rid,"comparison_run_"+n,runs[n])
    for key,val in {**totals[target],**reuse_stats["mixed_4320"]}.items():
        client.log_metric(rid,"comparison_"+key,val,step=STEPS)
    print(json.dumps({k:v for k,v in report.items() if k!="trials"}))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--include-diffusion",action="store_true")
    compare(parser.parse_args().include_diffusion)
