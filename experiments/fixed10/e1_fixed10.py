"""Joint scratch training on fixed 40-tic windows of E1 human-play."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import math
import os
import sys

import mlflow
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from core import Fixed10Policy, mlp, save
from reverse_transformer import ReverseTransformerWM
from runtime import write, exclusive
from uvmax_lower_data import CACHE, read_segment, read_native, decode_frame
from vision import VisualActionEncoder

OUT = Path(os.environ.get("E1_FIXED10_OUT", Path(__file__).resolve().parent / "runs/e1_fixed10_scratch_s17")).resolve()
SENSOR_OUT = OUT.parent / "e1_fixed10_rgbdm192_grid16_s17"
MIXED_OUT = OUT.parent / "e1_fixed10_rgbdm192_branches_s17"
EXPANDED_OUT = OUT.parent / "e1_fixed10_rgbdm192_branches4320_s17"
REPLAN_OUT = OUT.parent / "e1_remaining_replan_s17"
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
    def __init__(self, rows, start, length, seed, sampler=sample_window):
        self.sampler = sampler
        self.rows = rows
        self.start, self.length, self.seed = start, length, seed

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        rng = np.random.default_rng([self.seed, self.start+index])
        for _ in range(200):
            row = self.rows[rng.integers(len(self.rows))]
            t = rng.integers(16,row["frames"]-40)
            window = self.sampler(row["id"], t)
            if window is not None:
                return window
        raise ValueError("No eligible command window")


def normalize(a):
    return (a.float()/a.new_tensor([50,50,8192,255]).float()).flatten(-2)


def movement_repulsion_shift(interior, fields, temperature, strength):
    """A negative RBF-energy gradient in latent space, scaled per candidate."""
    # Compare the mean categorical distribution over the four native tics for
    # each movement field. Flags and within-decision tic ordering are excluded.
    probabilities = [(field / temperature).softmax(-1).mean(-2) for field in fields[:3]]
    movement = torch.cat(probabilities, dim=-1).flatten(1)
    distance_sq = torch.pdist(movement).square()
    bandwidth_sq = distance_sq.detach().median().clamp_min(1e-8)
    energy = torch.exp(-distance_sq / (2 * bandwidth_sq)).sum()
    gradient, = torch.autograd.grad(energy, interior)
    rms = gradient.square().mean((1, 2), keepdim=True).sqrt()
    scale = torch.maximum(rms, rms.median().clamp_min(1e-8))
    state_rms = interior.detach().square().mean((1, 2), keepdim=True).sqrt()
    return -strength * state_rms * gradient / scale


class HumanWM(Fixed10Policy):
    def __init__(self, vocab, *, remaining_conditioned=False, sensors=False):
        super().__init__()
        self.duration = nn.Embedding(10,512) if remaining_conditioned else None
        if self.duration is not None:
            nn.init.normal_(self.duration.weight,std=.02)
            self.reverse=ReverseTransformerWM(512,range(91,0,-10),full_history=True)
            self.offsets.append(nn.Linear(self.prior[-1].out_features//2,512,bias=False))
        self.encoder = (VisualActionEncoder(192,512,12,channels=5) if sensors
                        else VisualActionEncoder(96,512,32))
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

    def condition_goal(self,goal,h):
        if not 1<=h<=10 or (self.duration is None and h!=10):
            raise ValueError("Unsupported remaining horizon")
        return goal if self.duration is None else goal+self.duration.weight[h-1]

    def bridge(self,current,goal,code,h):
        if self.duration is None:
            return self.reverse_path(current,goal,code)
        history=[goal]
        for stage in range(h):
            fraction=(h-stage-1)/(h-stage)
            pred=self.reverse.predict_stage(current,history,fraction)
            history.append(pred+self.offsets[stage](code))
        return torch.stack(list(reversed(history)),dim=1)

    def training_bridge(self,current,goal,true,h):
        context = torch.cat((current,goal),-1)
        pm,pl = self.gaussian(self.prior(context))
        inner=F.pad(true[:,1:-1].flatten(1),(0,(10-h)*512))
        qm,ql = self.gaussian(self.posterior(torch.cat((context,inner),-1)))
        code = qm + torch.randn_like(qm)*(ql/2).exp() if self.training else pm
        path = self.bridge(current,goal,code,h)
        kl=(.5*(pl-ql+(ql-pl).exp()+(qm-pm).square()*(-pl).exp()-1)).sum(-1).mean()
        return path,dict(kl=kl)

    def objective(self,rgb,a,h=10):
        z,g = self.encode(rgb,a)
        z=z[:,-(h+1):]
        true = z.detach()
        goal=self.condition_goal(g,h)
        path, bridge_loss = self.training_bridge(z[:,0],goal,true,h)
        act = a[:,-h:]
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
        reverse_mse=F.mse_loss(path[:,1:-1],true[:,1:-1]) if h>1 else g.new_zeros(())
        if self.duration is not None:
            reverse_mse=F.mse_loss(path[:,:-1],true[:,:-1])
        metrics = dict(action_ce=torch.stack(ce).mean(),reverse_mse=reverse_mse,
                       forward_one=F.mse_loss(self.advance(z[:,:-1],encoded).float(),true[:,1:]),
                       forward_roll=F.mse_loss(roll.float(),true[:,1:]),goal_mse=F.mse_loss(end,g.detach()),
                       contrast=F.cross_entropy(sim,torch.arange(len(z),device=z.device)),
                       **bridge_loss)
        total = sum(v*(0.001 if k=="kl" else 1.) for k,v in metrics.items())
        aux = self.auxiliary_losses(z, path, a)
        if aux:
            total = total + aux["overlap_js"] + 0.5 * (aux["history_real_ce"] + aux["history_generated_ce"])
            metrics.update(aux)
        return total, metrics

    def auxiliary_losses(self, states, path, actions):
        return {}

    @torch.inference_mode(False)
    @torch.enable_grad()
    def refine_transformer_path(self, path, temperature, strength):
        """Refine z1..z9 of completed bridges with the eight diffusion guidance step sizes."""
        if len(path) < 3:
            return path
        result = path.detach().clone()
        interior = result[1:, 1:-1].detach().requires_grad_()
        # The first nine IDM decisions use (start,z1), ..., (z8,z9).
        # Start, goal, and candidate zero never receive an update.
        step_angle = math.pi / 16
        for step in range(8, 0, -1):
            fields = self.fields(torch.cat((result[1:, :1], interior), dim=1))
            shift = movement_repulsion_shift(interior, fields, temperature, strength)
            with torch.no_grad():
                interior.add_(shift, alpha=math.sin(step_angle) * math.sin(step * step_angle))
        return result

    def sample_bridge(self,s,goal,generator,temperature,h,*,repulsion_strength=0.):
        m,l = self.gaussian(self.prior(torch.cat((s,goal),-1)))
        noise = torch.randn(m.shape,generator=generator,device=m.device)
        noise[0].zero_()
        path = self.bridge(s,goal,m+noise*(l/2).exp()*temperature**0.5,h)
        if repulsion_strength:
            if self.duration is not None or h != 10:
                raise ValueError("Transformer movement repulsion requires a fixed ten-decision bridge")
            path = self.refine_transformer_path(path, temperature, repulsion_strength)
        return path

    @torch.no_grad()
    def propose(self,rgb,a,generator,*,count=8,temperature=1.0,h=10,scoring="endpoint",goal_actions=False,
                repulsion_strength=0.):
        """Optionally condition the bridge on the supplied final four action blocks.

        Both dynamics rankings always compare the predicted endpoint with the
        action-masked goal embedding used when fitting the forward visual head.
        """
        z,g = self.encode(rgb,a)
        return self.propose_from_latents(z[:,0],g,generator,count=count,temperature=temperature,h=h,
                                         scoring=scoring,repulsion_strength=repulsion_strength,
                                         bridge_goal=z[:,-1] if goal_actions else g)

    @torch.no_grad()
    def propose_from_latents(self,current,g,generator,*,count=8,temperature=1.0,h=10,
                             scoring="endpoint",repulsion_strength=0.,bridge_goal=None):
        """Plan from one current observation and a reusable image-goal embedding."""
        if current.ndim!=2 or current.shape[0]!=1 or g.shape!=current.shape:
            raise ValueError("Expected one pair of current and goal latents")
        if count < 1 or not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Sampling requires positive count and temperature")
        if not np.isfinite(repulsion_strength) or repulsion_strength < 0:
            raise ValueError("Repulsion strength must be finite and nonnegative")
        s = current.expand(count,-1)
        bridge_goal = (g if bridge_goal is None else bridge_goal).expand_as(s)
        g = g.expand_as(s)
        goal=self.condition_goal(bridge_goal,h)
        bridge_options = {"repulsion_strength": repulsion_strength} if repulsion_strength else {}
        path = self.sample_bridge(s,goal,generator,temperature,h,**bridge_options)
        fields = []
        for i,logits in enumerate(self.fields(path)):
            probs = (logits.flatten(0,-2)/temperature).softmax(-1)
            idx = torch.multinomial(probs,1,generator=generator).reshape(count,h,4)
            idx[0] = logits[0].argmax(-1)
            fields.append(getattr(self,f"values{i}")[idx])
        cmds = torch.stack(fields,-1)
        forward = self.rollout(s,normalize(cmds))
        endpoint_error = (self.visual(forward[:,-1])-g).square().mean(-1)
        if scoring=="endpoint":
            return cmds,endpoint_error
        if scoring not in ("trajectory","both","both_with_start"):
            raise ValueError(f"Unknown candidate score: {scoring}")
        # forward[:,0] is one decision ahead; path[:,0] is the start.
        intermediate = (forward[:,:-1]-path[:,1:-1]).square().mean(-1)
        trajectory_error = torch.cat((intermediate,endpoint_error[:,None]),dim=1).mean(1)
        if scoring=="both_with_start":
            if not hasattr(self,"start_reconstruction_error"):
                raise ValueError("This generator has no start reconstruction objective")
            return cmds,endpoint_error,trajectory_error,self.start_reconstruction_error(path[:,1:-1],s)
        if scoring=="both":
            return cmds,endpoint_error,trajectory_error
        return cmds,trajectory_error


class DiffusionHumanWM(HumanWM):
    """Joint conditional diffusion over the nine interior four-frame latents."""
    def __init__(self,vocab,*,sensors=False):
        super().__init__(vocab,sensors=sensors)
        from latent_diffusion import LatentDiffusionWM
        # Initialize all shared modules identically before replacing the generator.
        del self.reverse,self.prior,self.posterior,self.offsets
        self.diffusion=LatentDiffusionWM(512,256,tuple(range(90,0,-10)),8,joint=True)

    def diffusion_path(self,current,goal,noise):
        far_to_near=self.diffusion.unroll(current,goal,initial_noise=noise)
        return torch.cat((current[:,None],far_to_near.flip(1),goal[:,None]),dim=1)

    def training_bridge(self,current,goal,true,h):
        if h!=10:
            raise ValueError("The joint diffusion bridge requires ten decisions")
        targets=true[:,1:-1].flip(1)
        generator=None if self.training else torch.Generator(device=current.device).manual_seed(18)
        loss=self.diffusion.denoising_loss(current,goal,targets,generator=generator)
        noise=torch.randn_like(targets) if self.training else torch.zeros_like(targets)
        return self.diffusion_path(current,goal,noise),dict(diffusion_velocity_mse=loss)

    def sample_bridge(self,s,goal,generator,temperature,h,*,repulsion_strength=0.):
        if repulsion_strength:
            raise ValueError("Movement repulsion is supported for the fixed Transformer and history diffusion")
        noise=torch.randn((len(s),9,512),device=s.device,generator=generator)*temperature**0.5
        noise[0].zero_()
        return self.diffusion_path(s,goal,noise)


def make_policy(vocab,*,sensors,remaining=False,generator_type="transformer"):
    if generator_type=="start-reconstruction-transformer" and not remaining:
        from e1_fixed10_history import StartReconstructionWM
        return StartReconstructionWM(vocab,sensors=sensors)
    if generator_type=="overlap-transformer" and not remaining:
        from e1_fixed10_history import OverlapTransformerWM
        return OverlapTransformerWM(vocab,sensors=sensors)
    if generator_type=="history-diffusion" and not remaining:
        from e1_fixed10_history import HistoryDiffusionWM
        return HistoryDiffusionWM(vocab,sensors=sensors)
    if generator_type=="latent-diffusion" and not remaining:
        return DiffusionHumanWM(vocab,sensors=sensors)
    if generator_type!="transformer":
        raise ValueError("Unsupported generator for this horizon")
    return HumanWM(vocab,sensors=sensors,remaining_conditioned=remaining)


def run_dir(remaining, interval):
    if interval==5 and remaining:
        return OUT.parent/"e1_replan5_s17"
    if interval!=1:
        raise ValueError("The five-decision interval requires remaining-horizon training")
    return REPLAN_OUT if remaining else OUT


def experiment_dir(remaining,interval,sensors,branches,expanded,generator_type):
    base=EXPANDED_OUT if expanded else MIXED_OUT if branches else SENSOR_OUT if sensors else run_dir(remaining,interval)
    suffix={"transformer":"","latent-diffusion":"_diffusion","history-diffusion":"_history_diffusion",
            "overlap-transformer":"_overlap_transformer",
            "start-reconstruction-transformer":"_start_reconstruction_transformer"}[generator_type]
    return base.with_name(base.name+suffix)


def train(remaining=False, interval=1, sensors=False, branches=False, expanded=False, generator_type="transformer"):
    branches = branches or expanded
    if branches and not sensors:
        raise ValueError("Mixed training requires sensor observations")
    if sensors and (remaining or interval != 1):
        raise ValueError("RGBDM uses the fixed ten-decision policy")
    out=experiment_dir(remaining,interval,sensors,branches,expanded,generator_type)
    horizons=tuple(range(interval,11,interval)) if remaining else (10,)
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
    sampler = sample_window
    if sensors:
        import e1_fixed10_sensors as sensor_data
        sensor_data.verify(rows)
        sampler = sensor_data.sample_window
    write(out/"manifest.json",rows)
    sets = [set() for _ in range(4)]
    for r in splits["train"]:
        arr = native(r["id"])
        for i,v in enumerate(sets):
            v.update(np.unique(arr[:,i]).tolist())
    vocab = [sorted(v) for v in sets]
    model = make_policy(vocab,sensors=sensors,remaining=remaining,generator_type=generator_type).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=0.0002)
    start,best = 0,float("inf")
    contract = sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    if sensors:
        contract = sha256((contract + "rgbdm192-grid16-v1").encode() + sensor_data.MANIFEST.read_bytes()).hexdigest()
    if branches:
        import e1_fixed10_branches as branch_data
        branch_manifest=branch_data.EXPANDED_MANIFEST if expanded else branch_data.MANIFEST
        manifest=branch_manifest.read_bytes()
        branch_info=json.loads(manifest)
        train_ids={r["id"] for r in splits["train"]}
        sessions={r["session"] for r in splits["train"]}
        for r in branch_info["records"]:
            if (r["session"] not in sessions or r["segment"] not in train_ids or r["split"]!="train"
                    or any(key not in train_ids for seq in r["donors"] for key,_ in seq)):
                raise ValueError("Branch provenance crosses training split")
        contract=sha256(contract.encode()+manifest+b"mixed-even-human-odd-branch").hexdigest()
    if generator_type=="latent-diffusion":
        contract=sha256((contract+"-joint-vddim8-h256").encode()).hexdigest()
    if generator_type=="history-diffusion":
        contract=sha256((contract+"-history4-overlap3-v1").encode()).hexdigest()
    if generator_type in ("overlap-transformer","start-reconstruction-transformer"):
        contract=sha256((contract+"-transformer-idm-history4-overlap3-v1").encode()).hexdigest()
    if generator_type=="start-reconstruction-transformer":
        contract=sha256((contract+"-reconstruct-z0-generated-only-v1").encode()).hexdigest()
    for ck in ("resume.pt","previous.pt"):
        p = out/ck
        if p.exists():
            try:
                data = torch.load(p,map_location="cpu",weights_only=True)
            except Exception:
                if ck=="previous.pt" or not (out/"previous.pt").exists(): raise
                continue
            assert data["contract"]==contract and data["vocab"]==vocab
            model.load_state_dict(data["model"])
            opt.load_state_dict(data["optimizer"])
            start,best = data["step"],data["best"]
            break
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    exp = mlflow.set_experiment("Doom-E1-human-play-fixed10")
    meta = out/"mlflow.json"
    rid = json.loads(meta.read_text())["run_id"] if meta.exists() else None
    name="E1M1-E1M9-remaining-replan-s17" if remaining else "E1M1-E1M9-scratch-s17"
    if sensors:
        name = "E1M1-E1M9-fixed10-RGBDM192-grid16-L2-s17"
    if branches:
        name += "-random-branch-mix"
    if expanded:
        name += "-4320-starts"
    if generator_type=="latent-diffusion":
        name += "-joint-diffusion"
    if generator_type=="history-diffusion":
        name += "-history-readout-diffusion"
    if generator_type in ("overlap-transformer","start-reconstruction-transformer"):
        name += "-"+generator_type
    run = mlflow.start_run(run_id=rid,run_name="E1M1-E1M9-replan5-s17" if interval==5 else name)
    write(meta,dict(run_id=run.info.run_id,experiment_id=exp.experiment_id))
    mlflow.log_params(dict(initialization="all_random",source="human-play+random-branch" if branches else "human-play",maps="E1M1-E1M9",
                           batch=BATCH,updates=STEPS,seed=17,history=4,horizon_decisions=10,
                           tics_per_decision=4,train_segments=len(splits["train"]),manifest=contract))
    mlflow.log_param("bridge_generator",generator_type)
    if generator_type=="start-reconstruction-transformer":
        mlflow.log_params(dict(start_reconstruction_weight=1.0,start_reconstruction_inputs="generated_z9_to_z1",
                               start_reconstruction_target="detached_observed_z0",reverse_predictions=10))
    if generator_type in ("overlap-transformer","start-reconstruction-transformer"):
        mlflow.log_params(dict(action_decoder="pairwise_IDM", auxiliary_readout="four_incoming_decisions",
                               overlap="previous_last3_vs_current_first3_JS",overlap_weight=1.0,
                               real_history_ce_weight=0.5,generated_history_ce_weight=0.5,
                               terminal_history_target="real_z10_train_only",goal_condition="action_masked"))
    if generator_type in ("latent-diffusion","history-diffusion"):
        mlflow.log_params(dict(diffusion_stages=len(model.diffusion.schedule),denoising_steps=8,denoiser_hidden=256,
                               diffusion_target="joint_latent_residual_velocity"))
    if generator_type=="history-diffusion":
        mlflow.log_params(dict(action_decoder="single_latent_four_incoming_decisions",execute_slot="newest",
                               overlap="within_candidate_adjacent_three_slots_JS",overlap_weight=1.0,
                               real_history_ce_weight=0.5,generated_history_ce_weight=0.5,
                               terminal_target="action_bearing_z10",goal_condition="action_masked"))
    if sensors:
        mlflow.log_params(dict(image_size=192,channels="RGB,depth,enemy_mask",patch_pixels=12,
                               grid="16x16",spatial_layers=2,temporal_layers=2,width=512,
                               parameters=sum(p.numel() for p in model.parameters()),
                               sensor_segments=len(rows),sensor_frames=sum(r["frames"] for r in rows)))
    if branches:
        mlflow.log_params(dict(branch_source="shuffled_train_human_4tic_chunks",human_per_batch=8,
                               branches_per_batch=8,branch_seed=branch_info["seed"],
                               branch_starts=branch_info["starts"],branch_windows=branch_info["branches"],
                               branch_manifest=str(branch_manifest)))
    if remaining:
        mlflow.log_params(dict(horizons="5,10" if interval==5 else "1..10",reverse_calls="one_per_remaining_decision",
                               execute_decisions=interval,temperature=1,candidates=32))
        if interval==5:
            mlflow.log_param("candidate_scoring","trajectory_mean_mse")
    if start<STEPS:
        windows=Windows(splits["train"],start*BATCH,(STEPS-start)*BATCH,17,sampler)
        if branches:
            windows=branch_data.MixedWindows(windows,branch_manifest)
        loader = DataLoader(windows,
                            batch_size=BATCH,num_workers=6,pin_memory=True)
        dev = DataLoader(Windows(splits["dev"],0,BATCH*4,18,sampler),batch_size=BATCH)
        dev_batches = [tuple(x.cuda() for x in batch) for batch in dev]
        for step,(rgb,a) in enumerate(loader,start+1):
            model.train()
            images=rgb.cuda(non_blocking=True)
            commands=a.cuda(non_blocking=True)
            h=horizons[(step-1)%len(horizons)]
            for attempt in range(2 if branches else 1):
                torch.cuda.manual_seed(17+step)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",torch.bfloat16):
                    loss,metrics=model.objective(images,commands,h)
                loss.backward()
                try:
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
                except RuntimeError as exc:
                    if not branches or "non-finite" not in str(exc):
                        raise
                    bad=[name for name,param in model.named_parameters()
                         if param.grad is not None and not torch.isfinite(param.grad).all().item()]
                    write(out/f"gradient-{step}-{attempt}.json",dict(step=step,attempt=attempt,
                          loss=loss.item(),nonfinite_gradient_tensors=bad))
                    if not bad and torch.isfinite(loss).item():
                        # Finite float32 gradients can overflow when squared for the L2 norm.
                        grads=[p.grad for p in model.parameters() if p.grad is not None]
                        norm=torch.linalg.vector_norm(torch.stack([
                            torch.linalg.vector_norm(g,dtype=torch.float64) for g in grads]))
                        if not torch.isfinite(norm).item():
                            raise
                        scale=(5/(norm+1e-6)).clamp(max=1)
                        for grad in grads:
                            grad.mul_(scale.to(grad.dtype))
                        write(out/f"stable-clip-{step}.json",dict(step=step,norm=norm.item()))
                        break
                    if attempt:
                        raise
                    continue
                break
            opt.step()
            if step==1 or step%50==0:
                vals = {"train_"+k:v.item() for k,v in metrics.items()}
                vals["train_loss"] = loss.item()
                if step==1 or step%250==0:
                    model.eval()
                    with torch.no_grad(),torch.autocast("cuda",torch.bfloat16):
                        val = np.mean([model.objective(*batch,h)[0].item() for h in horizons for batch in dev_batches])
                    vals["val_loss"] = val
                    state = dict(model=model.state_dict(),vocab=vocab,step=step,contract=contract,generator_type=generator_type)
                    if val<best:
                        best=float(val)
                        save(out/"policy.pt",state)
                    save(out/"next.pt",dict(**state,optimizer=opt.state_dict(),best=best))
                    if (out/"resume.pt").exists(): os.replace(out/"resume.pt",out/"previous.pt")
                    os.replace(out/"next.pt",out/"resume.pt")
                mlflow.log_metrics(vals,step=step)
                write(out/"progress.json",dict(step=step,budget=STEPS,time=time.time(),**vals))
                print(step,vals,flush=True)
    if remaining:
        from e1_remaining_eval import evaluate
    else:
        from e1_fixed10_eval import evaluate
    write(out/"phase.json",{"phase":"evaluation"})
    if not remaining:
        scores=evaluate(splits["test"],sensors=sensors,run_dir=out)
    elif interval==5:
        scores=evaluate(splits["test"],scoring="trajectory",interval=5,run_dir=out)
    else:
        scores=evaluate(splits["test"])
    mlflow.log_metrics(scores,step=STEPS)
    mlflow.end_run()
    write(out/"done.json",dict(step=STEPS,**scores))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--remaining",action="store_true")
    parser.add_argument("--interval",type=int,choices=(1,5),default=1)
    parser.add_argument("--sensors",action="store_true")
    parser.add_argument("--branches",action="store_true")
    parser.add_argument("--expanded",action="store_true")
    parser.add_argument("--generator",choices=("transformer","latent-diffusion","history-diffusion","overlap-transformer","start-reconstruction-transformer"),default="transformer")
    args=parser.parse_args()
    out=experiment_dir(args.remaining,args.interval,args.sensors,args.branches,args.expanded,args.generator)
    out.mkdir(parents=True,exist_ok=True)
    with exclusive(out/"worker.lock"):
        train(args.remaining,args.interval,args.sensors,args.branches,args.expanded,args.generator)
