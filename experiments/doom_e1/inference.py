"""Generate all 4096 proposals with a saved or independently trained system."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from verify import INDEX, K, archive, select, pool, play, require

PAPER = ("lewm","actswm","lewam","injepa")
WEIGHTS = Path("weights")
VJEPA = Path("data/vjepa.pt")


def source(tag):
    return Path("c4") / ("forward" if tag=="no_goal" else tag.rstrip("5"))


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def restore(tag):
    ck = load(WEIGHTS / f"{tag}.pt")
    if "base" in ck:
        ck.update(load(ck.pop("base")))
    if "parts" in ck:
        tensors = {}
        for part in ck.pop("parts"):
            shard = load(WEIGHTS / part)
            require(not tensors.keys() & shard.keys(), "Duplicate parameter")
            tensors.update(shard)
        ck["model"] = tensors
    require(ck["step"] == INDEX[tag]["step"], "Wrong step")
    return ck


def system(tag, ck, uv, device):
    if tag in PAPER:
        from experiments.doom_baselines.profiles import make_model
        from experiments.doom_baselines.common import Config
        spec = ck["spec"]
        require(spec["data"] == uv.identity and spec["model"]==tag, "Wrong paper model or inputs")
        model = make_model(tag, Config(**spec["config"]), vjepa_weights=VJEPA)
        model.load_state_dict(ck["model"],strict=True)
    else:
        sys.path.insert(0,str(source(tag).resolve()))
        from axes_reverse_wm import load_encoder, ReverseWM
        from axes_gru_joint import replace_dynamics
        from axes_tgru import TimeGRU
        from axes_local import head
        encoder, meta = load_encoder(Path("inputs/initial.pt"))
        cfg = ck["config"]
        require(cfg["encoder_sha256"]==meta["encoder_sha256"] and cfg==restore(tag)["config"], "Wrong C4 recipe")
        replace_dynamics(encoder)
        encoder.load_state_dict(ck["encoder"])
        encoder.time_ranking = True
        if tag=="forward":
            from axes_variants import ForwardWM
            model = ForwardWM(encoder,"C")
        else:
            model = ReverseWM(encoder,"C")
        model.goal_history = cfg["goal_history"]
        model.bridge.reverse.direct_prediction = True
        model.local_head = head()
        model.tgru = TimeGRU()
        for name in ("bridge","local_head","tgru"):
            getattr(model,name).load_state_dict(ck[name],strict=True)
    return model.eval().requires_grad_(False).to(device)


def propose(tag, model, uv, site, device, count=K):
    seed = int(site.session[:8],16)+site.tick+17
    if tag in PAPER:
        from experiments.doom_baselines.propose import generate
        data,_ = generate(model,uv.observation(site.segment,site.tick,device),count,seed)
        return data["wires"], {"costs":np.asarray(data["costs"])}
    from axes_selection_eval import propose as c4_propose
    frames, actions = uv.window(site.segment,site.tick)
    wires,_,scores = c4_propose(model,frames,actions,count,20.,seed)
    return wires,{k:scores[k].cpu().numpy() for k in ("time","t_mid","mean")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag",choices=INDEX)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--sites",type=int,default=90)
    p.add_argument("--device",default="cuda")
    p.add_argument("--smoke",action="store_true",help="Run 2 candidates at one site, without DSDA")
    p.add_argument("--strict",action="store_true",help="Require original commands, picks and replay labels")
    p.add_argument("--out",type=Path,default=Path("runs/predictions"))
    a=p.parse_args()
    require(1<=a.sites<=90, "Invalid site count")
    tag=a.tag
    uv,items = pool(3 if tag in PAPER else 5)
    ck = load(a.checkpoint) if a.checkpoint else restore(tag)
    require(ck["step"]==INDEX[tag]["step"], "Wrong checkpoint step")
    model = system(tag,ck,uv,a.device)
    if a.smoke:
        wires,scores=propose(tag,model,uv,items[0],a.device,2)
        print(tag, "smoke", len(wires), select(tag,scores))
        return
    from experiments.doom_baselines.replay_baseline import _runtime
    runtime=_runtime(Path.cwd())
    with (a.checkpoint or WEIGHTS/f"{tag}.pt").open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    dest = a.out/tag/digest
    dest.mkdir(parents=True,exist_ok=True)
    ref=archive(tag)
    results=[]
    for i,site in enumerate(items[:a.sites]):
        path=dest/(site.name+".npz")
        if path.exists():
            with np.load(path) as data:
                got=dict(data)
        else:
            wires,scores=propose(tag,model,uv,site,a.device)
            j=select(tag,scores)
            hits=play(runtime,site,wires)
            raw=np.frombuffer(bytes.fromhex("".join(wires)),np.uint8).reshape(K,160)
            got=dict(wires=raw,hits=hits,index=j,**scores)
            tmp=path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,**got)
            tmp.replace(path)
        j=int(got["index"])
        same=int(np.all(got["wires"]==ref["wires"][i],axis=1).sum())
        match=j==select(tag,{key:v[i] for key,v in ref.items()})
        hits=got["hits"]
        exact=bool(same==K and match and np.array_equal(hits,ref["hits"][i]))
        if a.strict:
            require(exact,f"Different proposals, selection or hits at {site.name} ({same}/{K} identical)")
        row=dict(site=site.name,selected=int(hits[j]),oracle=int(hits.any()),hits=int(hits.sum()),
                 index=j,matching_commands=same,exact=exact)
        results.append(row)
        print(json.dumps(row),flush=True)
    report=dict(tag=tag,sites=len(results),candidates=K,
                **{k:sum(r[k] for r in results) for k in ("selected","oracle","hits","exact")})
    print(report)
    (dest/f"results-{len(results)}.json").write_text(json.dumps(dict(report,rows=results),indent=2))


if __name__=="__main__":
    main()
