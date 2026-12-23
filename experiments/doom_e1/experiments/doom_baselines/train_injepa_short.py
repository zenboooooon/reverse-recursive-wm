"""Train one Doom baseline on the frozen UV schedule (explicit invocation only)."""
import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from . import Batch, Inputs, MODELS
from .profiles import config_for, make_model, frozen_reference
from .data import BranchData, UVData, make_batch


def add_data_args(parser):
    parser.add_argument("--doom-root", type=Path, required=True, help="vizdoom_freedoom2_map01 directory")
    parser.add_argument("--extra-bank", type=Path, help="Override the second sensor-bank location")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--vjepa-weights", type=Path, help="Official ViT-B EMA checkpoint for spatial InJepa")


def write_checkpoint(path, spec, model, optimizer, step, device):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(spec=spec, step=step, model=model.state_dict(), optimizer=optimizer.state_dict(),
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None), tmp)
    if path.exists():
        # Keep the last fully written optimizer + RNG state across interruptions.
        previous = path.with_name("previous.pt")
        if not previous.exists() or not path.samefile(previous):
            link = path.with_name(f"previous-{os.getpid()}.tmp")
            os.link(path, link)
            link.replace(previous)
    tmp.replace(path)


def write_status(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def optimization(name, cfg, steps, lr=None):
    """Doom budgets retain the relative InJepa checkpoint and peak LR ratios."""
    if cfg.profile == "common":
        return dict(lr=3e-4 if lr is None else lr, weight_decay=.01, schedule=0, warmup=0)
    default, decay, warm = {
        "actswm": (1e-4, .001, .1), "lewm": (5e-5, .001, .1),
        "lewam": (1.5e-4, .0001, .1), "injepa": (3e-4, .001, .01)
    }[name]
    length = round(steps * 30 / 12) if name == "injepa" else steps
    return dict(lr=default if lr is None else lr, weight_decay=decay,
                schedule=length, warmup=max(1, round(warm * length)))


def lr_scale(step, schedule, warmup):
    if not schedule:
        return 1.
    if step <= warmup:
        return step / warmup
    return .5 + .5 * math.cos(math.pi * (step - warmup) / (schedule - warmup))


def optimizer_for(model, spatial, recipe):
    params = [p for p in model.parameters() if p.requires_grad]
    if spatial:
        groups = [dict(params=list(model.q.parameters()), peak=recipe["lr"] * 2 / 3),
                  dict(params=[p for part in (model.action, model.g, model.f)
                               for p in part.parameters()], peak=recipe["lr"])]
    else:
        groups = [dict(params=params, peak=recipe["lr"])]
    return torch.optim.AdamW(groups, lr=recipe["lr"], weight_decay=recipe["weight_decay"])


def microbatches(batch, size):
    if not size:
        yield batch
        return
    x = batch.inputs
    for start in range(0, len(x.frames), size):
        ix = slice(start, start + size)
        yield Batch(Inputs(x.frames[ix], x.past[ix], x.goal[ix]), batch.future[ix], batch.actions[ix])


def accumulate(model, batch, *, spatial, bf16):
    # One window already contains 10 spatial departure targets. The frozen
    # encoder and Q/G/F have no cross-example BatchNorm or SIGReg.
    totals = {}
    for part in microbatches(batch, 1 if spatial else None):
        weight = len(part.actions) / len(batch.actions)
        with torch.autocast(part.actions.device.type, dtype=torch.bfloat16, enabled=bf16):
            values = model.loss(part)
        (values["loss"] * weight).backward()
        for k, v in values.items():
            totals[k] = totals.get(k, 0.) + v.detach() * weight
    return totals


def run(args):
    cfg = config_for(args.model, args.profile, channels=args.channels, dim=args.dim)
    assert args.model == "injepa" and args.steps == 1000
    recipe = optimization(args.model, cfg, 20000, args.lr)
    if min(args.steps, args.batch, args.save_every, recipe["lr"]) <= 0 or args.branch_origins < 0:
        raise ValueError("Invalid training settings")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    spatial = args.profile == "paper" and args.model == "injepa"
    bf16 = spatial and device.type == "cuda" and torch.cuda.is_bf16_supported()
    uv = UVData(args.doom_root, cfg, args.extra_bank)
    if args.steps * args.batch > len(uv):
        raise ValueError("Requested more samples than available in schedule.npy")
    branches = BranchData(uv) if args.branch_origins else None
    if branches and len(branches) < args.branch_origins:
        raise ValueError("Insufficient branch origins")
    spec = dict(format=1, model=args.model, config=asdict(cfg), seed=args.seed, batch=args.batch,
                **recipe, data=uv.identity, bf16=bf16, **frozen_reference(args.model, cfg), branch_origins=args.branch_origins,
                branch_manifest=branches.identity if branches else None, device_type=device.type)
    model = make_model(args.model, cfg, vjepa_weights=args.vjepa_weights)
    if not args.resume and args.profile == "paper" and args.model == "lewam":
        model.fit_action_stats(uv)
    model.to(device).train()
    optimizer = optimizer_for(model, spatial, recipe)
    path = args.out / "latest.pt"
    start = 0
    if args.resume:
        ck = torch.load(path, weights_only=True, map_location="cpu")
        previous = ck["spec"]
        if "profile" not in previous["config"]:
            # The original CNN checkpoints used a constant LR and a single group.
            previous["config"]["profile"] = "common"
            previous.update(weight_decay=.01, schedule=0, warmup=0, bf16=False)
            ck["optimizer"]["param_groups"][0]["peak"] = previous["lr"]
        if previous != spec:
            raise ValueError("Checkpoint settings or data manifests differ")
        start = ck["step"]
        if start > args.steps:
            raise ValueError("Checkpoint has passed the requested final step")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"], device)
        del ck
        if start == args.steps:
            write_status(args.out / "done.json", dict(step=start, model=args.model))
            return
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write_status(args.out / "spec.json", spec)

    # Independent loader RNG. Restart at the exact next schedule entry.
    loader = DataLoader(uv, batch_size=args.batch, num_workers=args.workers,
                        sampler=range(start * args.batch, args.steps * args.batch),
                        generator=torch.Generator().manual_seed(args.seed),
                        pin_memory=device.type == "cuda")
    print(json.dumps(dict(**spec, trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                          start=start, steps=args.steps)), flush=True)
    started = time.monotonic()
    for step, (frames, actions) in enumerate(loader, start=start + 1):
        optimizer.zero_grad(set_to_none=True)
        scale = lr_scale(step, recipe["schedule"], recipe["warmup"])
        for group in optimizer.param_groups:
            group["lr"] = group["peak"] * scale
        losses = accumulate(model, make_batch(frames, actions, device), spatial=spatial, bf16=bf16)
        if branches:
            batch = branches.sample(args.seed, step - 1, args.branch_origins, device)
            aux = accumulate(model, batch, spatial=spatial, bf16=bf16)
            losses.update({"branch_" + k: v for k, v in aux.items()})
        norms = [torch.nn.utils.clip_grad_norm_(group["params"], 1., error_if_nonfinite=True)
                 for group in optimizer.param_groups]
        optimizer.step()
        if step == start + 1 or step % 50 == 0 or step == args.steps:
            row = {k: float(v.detach()) for k, v in losses.items()}
            row.update(step=step, grad_norm=max(float(n) for n in norms), lr=recipe["lr"] * scale, elapsed_s=time.monotonic() - started,
                       transitions=step * 10 * args.batch,
                       branch_transitions=step * 5 * 8 * args.branch_origins)
            print(json.dumps(row, allow_nan=False), flush=True)
            write_status(args.out / "progress.json", row)
        if step % args.save_every == 0 or step == args.steps:
            write_checkpoint(path, spec, model, optimizer, step, device)
    if step != args.steps:
        raise RuntimeError("Schedule ended before target step")
    write_status(args.out / "done.json", dict(step=step, model=args.model))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=("paper", "common"), default="paper")
    parser.add_argument("--channels", type=int, choices=(3, 5), default=3)
    parser.add_argument("--dim", type=int)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--lr", type=float, help="Override the profile peak LR")
    parser.add_argument("--branch-origins", type=int, default=0, help="Training roots per update, eight branches each")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
