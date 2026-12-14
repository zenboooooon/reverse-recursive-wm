"""Joint scratch training on fixed 40-tic windows of E1 human-play."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import os
import sys

import mlflow
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from core import Fixed10Policy, mlp, save
from runtime import write, exclusive
from uvmax_lower_data import CACHE, read_segment, read_native, decode_frame
from vision import VisualActionEncoder

OUT = Path(os.environ.get("E1_FIXED10_OUT", Path(__file__).resolve().parent / "runs/e1_fixed10_scratch_s17")).resolve()
LEVELS = {f"E1M{i}" for i in range(1,10)}
STEPS, BATCH = 20000, 16


@lru_cache(maxsize=128)
def native(key):
    return read_native(CACHE/"segments"/key)


def sample_window(key, t):
    path = CACHE/"segments"/key
    packed, offsets, _, valid = read_segment(path)
    ticks = t + np.arange(-3,11)*4
    ix = ticks[:,None] + np.arange(-3,1)
    if not valid[ix].all():
        return None
    rgb = np.stack([decode_frame(packed[offsets[i]:offsets[i+1]]) for i in ticks])
    return rgb, native(key)[ix].astype(np.int32)


class Windows(Dataset):
    def __init__(self, rows, start, length, seed):
        self.rows = rows
        self.start, self.length, self.seed = start, length, seed

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        rng = np.random.default_rng([self.seed, self.start+index])
        for _ in range(200):
            row = self.rows[rng.integers(len(self.rows))]
            t = rng.integers(16,row["frames"]-40)
            window = sample_window(row["id"], t)
            if window is not None:
                return window
        raise ValueError("No eligible command window")


def normalize(a):
    return (a.float()/a.new_tensor([50,50,8192,255]).float()).flatten(-2)


class HumanWM(Fixed10Policy):
    def __init__(self, vocab):
        super().__init__()
        self.encoder = VisualActionEncoder(96,512,32)
        self.encoder.action_embedding = nn.Linear(16,16)
        self.sizes = [len(v) for v in vocab]
        for i,v in enumerate(vocab):
            self.register_buffer(f"values{i}", torch.tensor(v))
        self.idm = mlp(1536,384,4*sum(self.sizes))
        self.action_embedding = nn.Linear(16,64)

    def encode(self, rgb, a):
        b = len(rgb)
        visual = self.encoder.visual(rgb.flatten(0,1)).reshape(b,14,512)
        ix = torch.arange(11,device=a.device)[:,None]+torch.arange(4,device=a.device)
        frames = visual[:,ix].reshape(-1,4,512)
        history = normalize(a)[:,ix].reshape(-1,4,16)
        valid = torch.ones(history.shape[:2],device=a.device,dtype=torch.bool)
        z = self.encoder.fuse(frames,history,valid).reshape(b,11,512)
        goal = self.encoder.fuse(visual[:,-4:],normalize(a[:,-4:])*0,valid[:b]&False)
        return z.float(),goal.float()

    def fields(self,path):
        logits = self.action_logits(path)
        return logits.reshape(*logits.shape[:2],4,-1).split(self.sizes,-1)

    def objective(self,rgb,a):
        z,g = self.encode(rgb,a)
        true = z.detach()
        context = torch.cat((z[:,0],g),-1)
        pm,pl = self.gaussian(self.prior(context))
        qm,ql = self.gaussian(self.posterior(torch.cat((context,true[:,1:-1].flatten(1)),-1)))
        code = qm + torch.randn_like(qm)*(ql/2).exp() if self.training else pm
        path = self.reverse_path(z[:,0],g,code)
        act = a[:,4:]
        ce = []
        for i,logits in enumerate(self.fields(path)):
            vocab = getattr(self,f"values{i}")
            labels = torch.searchsorted(vocab, act[...,i].contiguous()).clamp_max(len(vocab)-1)
            known = vocab[labels]==act[...,i]
            loss = F.cross_entropy(logits.flatten(0,-2),labels.flatten(),reduction="none")
            ce.append((loss*known.flatten()).sum()/known.sum().clamp_min(1))
        encoded = normalize(act)
        roll = self.rollout(z[:,0],encoded)
        end = self.visual(roll[:,-1]).float()
        sim = F.normalize(end)@F.normalize(g).T / 0.1
        metrics = dict(action_ce=torch.stack(ce).mean(),reverse_mse=F.mse_loss(path[:,1:-1],true[:,1:-1]),
                       forward_one=F.mse_loss(self.advance(z[:,:-1],encoded).float(),true[:,1:]),
                       forward_roll=F.mse_loss(roll.float(),true[:,1:]),goal_mse=F.mse_loss(end,g.detach()),
                       contrast=F.cross_entropy(sim,torch.arange(len(z),device=z.device)),
                       kl=(.5*(pl-ql+(ql-pl).exp()+(qm-pm).square()*(-pl).exp()-1)).sum(-1).mean())
        total = sum(v*(0.001 if k=="kl" else 1.) for k,v in metrics.items())
        return total, metrics

    @torch.no_grad()
    def propose(self,rgb,a,generator,*,count=8,temperature=1.0):
        if count < 1 or not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Sampling requires positive count and temperature")
        z,g = self.encode(rgb,a)
        s = z[:,:1].reshape(1,-1).expand(count,-1)
        g = g.expand_as(s)
        m,l = self.gaussian(self.prior(torch.cat((s,g),-1)))
        noise = torch.randn(m.shape,generator=generator,device=m.device)
        noise[0].zero_()
        path = self.reverse_path(s,g,m+noise*(l/2).exp()*temperature**0.5)
        fields = []
        for i,logits in enumerate(self.fields(path)):
            probs = (logits.flatten(0,-2)/temperature).softmax(-1)
            idx = torch.multinomial(probs,1,generator=generator).reshape(count,10,4)
            idx[0] = logits[0].argmax(-1)
            fields.append(getattr(self,f"values{i}")[idx])
        cmds = torch.stack(fields,-1)
        end = self.visual(self.rollout(s,normalize(cmds))[:,-1])
        return cmds,(end-g).square().mean(-1)


def train():
    from copy import deepcopy
    from hashlib import sha256
    import time
    torch.manual_seed(17)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    index = json.loads((CACHE/"index.json").read_text())
    rows = [r for r in index["segments"] if r["level"] in LEVELS]
    assert all(r["source"]=="human-play" and r["category"]=="UV Max" for r in rows)
    assert len({r["session"] for r in rows})==len({(r["session"],r["split"]) for r in rows})
    splits = {s:[r for r in rows if r["split"]==s] for s in ("train","dev","test")}
    assert all({r["level"] for r in rs}==LEVELS for rs in splits.values())
    write(OUT/"manifest.json",rows)
    sets = [set() for _ in range(4)]
    for r in splits["train"]:
        arr = native(r["id"])
        for i,v in enumerate(sets):
            v.update(np.unique(arr[:,i]).tolist())
    vocab = [sorted(v) for v in sets]
    model = HumanWM(vocab).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=0.0002)
    start,best = 0,float("inf")
    contract = sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    for ck in ("resume.pt","previous.pt"):
        p = OUT/ck
        if p.exists():
            try:
                data = torch.load(p,map_location="cpu",weights_only=True)
            except Exception:
                if ck=="previous.pt" or not (OUT/"previous.pt").exists(): raise
                continue
            assert data["contract"]==contract and data["vocab"]==vocab
            model.load_state_dict(data["model"])
            opt.load_state_dict(data["optimizer"])
            start,best = data["step"],data["best"]
            break
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI","http://127.0.0.1:5000"))
    exp = mlflow.set_experiment("Doom-E1-human-play-fixed10")
    meta = OUT/"mlflow.json"
    rid = json.loads(meta.read_text())["run_id"] if meta.exists() else None
    run = mlflow.start_run(run_id=rid,run_name="E1M1-E1M9-scratch-s17")
    write(meta,dict(run_id=run.info.run_id,experiment_id=exp.experiment_id))
    mlflow.log_params(dict(initialization="all_random",source="human-play",maps="E1M1-E1M9",
                           batch=BATCH,updates=STEPS,seed=17,history=4,horizon_decisions=10,
                           tics_per_decision=4,train_segments=len(splits["train"]),manifest=contract))
    if start<STEPS:
        loader = DataLoader(Windows(splits["train"],start*BATCH,(STEPS-start)*BATCH,17),
                            batch_size=BATCH,num_workers=6,pin_memory=True)
        dev = DataLoader(Windows(splits["dev"],0,BATCH*4,18),batch_size=BATCH)
        dev_batches = [tuple(x.cuda() for x in batch) for batch in dev]
        for step,(rgb,a) in enumerate(loader,start+1):
            model.train()
            torch.cuda.manual_seed(17+step)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",torch.bfloat16):
                loss,metrics = model.objective(rgb.cuda(non_blocking=True),a.cuda(non_blocking=True))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
            opt.step()
            if step==1 or step%50==0:
                vals = {"train_"+k:v.item() for k,v in metrics.items()}
                vals["train_loss"] = loss.item()
                if step==1 or step%250==0:
                    model.eval()
                    with torch.no_grad(),torch.autocast("cuda",torch.bfloat16):
                        val = np.mean([model.objective(*batch)[0].item() for batch in dev_batches])
                    vals["val_loss"] = val
                    state = dict(model=model.state_dict(),vocab=vocab,step=step,contract=contract)
                    if val<best:
                        best=float(val)
                        save(OUT/"policy.pt",state)
                    save(OUT/"next.pt",dict(**state,optimizer=opt.state_dict(),best=best))
                    if (OUT/"resume.pt").exists(): os.replace(OUT/"resume.pt",OUT/"previous.pt")
                    os.replace(OUT/"next.pt",OUT/"resume.pt")
                mlflow.log_metrics(vals,step=step)
                write(OUT/"progress.json",dict(step=step,budget=STEPS,time=time.time(),**vals))
                print(step,vals,flush=True)
    from e1_fixed10_eval import evaluate
    write(OUT/"phase.json",{"phase":"evaluation"})
    scores = evaluate(splits["test"])
    mlflow.log_metrics(scores,step=STEPS)
    mlflow.end_run()
    write(OUT/"done.json",dict(step=STEPS,**scores))


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    with exclusive(OUT/"worker.lock"):
        train()
