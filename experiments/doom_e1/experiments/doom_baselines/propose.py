"""Save all legal trajectories and selections before any execution in Doom."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import Config
from .profiles import make_model, frozen_reference
from .common import encode_actions, pack_wire, quantize
from .data import UVData, digest, make_batch
from .metrics import diagnostics
from .sites import sites
from .train import add_data_args


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_model(args, device):
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    spec = ck["spec"]
    cfg = Config(**spec["config"])
    if spec["format"] != 1 or cfg.horizon != 10:
        raise ValueError("Expected a 10-decision Doom baseline checkpoint")
    model_name = spec["model"]
    if getattr(args, "require_step", None) is not None and ck["step"] != args.require_step:
        raise ValueError("Wrong training step for this experiment")
    if getattr(args, "require_model", None) is not None and model_name != args.require_model:
        raise ValueError("Wrong model for this experiment")
    options = {}
    if model_name == "lewam":
        options["refine_steps"] = 5 if args.refine_steps is None else args.refine_steps
    elif args.refine_steps is not None:
        raise ValueError("Only LeWAM supports --refine-steps")
    if model_name == "injepa":
        options["feedback"] = args.feedback or "full"
    elif args.feedback is not None:
        raise ValueError("Only InJepa supports --feedback")
    expected = frozen_reference(model_name, cfg)
    if any(spec.get(k) != v for k, v in expected.items()):
        raise ValueError("Frozen encoder identity does not match the checkpoint")
    model = make_model(model_name, cfg, vjepa_weights=getattr(args, "vjepa_weights", None), **options)
    model.load_state_dict(ck["model"], strict=True)
    model.eval().requires_grad_(False).to(device)
    return model, dict(spec=spec, checkpoint=digest(args.checkpoint), step=ck["step"], options=options)


@torch.no_grad()
def generate(model, inputs, k, seed):
    device = inputs.frames.device
    generator = torch.Generator(device=device).manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    plan = model.plan(inputs, k, generator)
    if plan.actions.shape != (1, k, 10, 36) or plan.costs.shape != (1, k):
        raise ValueError("Invalid plan dimensions")
    selected = int(plan.costs[0].argmin())
    wires = pack_wire(plan.actions[0])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = (time.perf_counter() - start) * 1000
    if not torch.isfinite(plan.costs).all() or not torch.equal(plan.actions, quantize(plan.actions)):
        raise ValueError("Nonfinite scores or trajectory changed after selection")
    record = dict(seed=seed, ms=elapsed, unique=len(set(wires)), selected=selected,
                  wires=[w.hex() for w in wires], costs=plan.costs[0].tolist())
    return record, plan.actions[:, selected]


def negatives(uv, pool, site, seed, device):
    # Different held-out sessions, chosen independently of the method and score.
    rng = np.random.default_rng(seed)
    seen = {site.session}
    samples = []
    for i in rng.permutation(len(pool)):
        other = pool[i]
        if other.session in seen:
            continue
        seen.add(other.session)
        ticks = other.tick + 4 * np.arange(1, 11)
        samples.append(uv.commands(other.segment, ticks))
        if len(samples) == 4:
            return encode_actions(torch.as_tensor(np.stack(samples)[None], device=device))
    raise ValueError("ACC5 requires four other held-out sessions")


def _checksum(record):
    payload = json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _resume_site(path, manifest, site, goal, seed, candidates):
    record = json.loads(path.read_text())
    checksum = record.pop("checksum", None)
    if (checksum != _checksum(record) or record["identity"] != manifest
            or record["site"] != site.name or record["goal"] != goal.name
            or record["seed"] != seed or len(record["wires"]) != candidates
            or len(record["costs"]) != candidates or record["selected"] != np.argmin(record["costs"])):
        raise ValueError(f"Corrupt or incompatible proposals at {site.name}")
    return record


def _selected(record, device):
    wire = bytes.fromhex(record["wires"][record["selected"]])
    commands = np.frombuffer(wire, dtype=np.int8).reshape(1, 10, 4, 4).astype(np.int32)
    commands[..., 2] *= 256
    return encode_actions(torch.as_tensor(commands, device=device))


def run(args):
    if args.candidates < 1 or args.warmup < 0 or args.limit is not None and args.limit < 1:
        raise ValueError("Invalid candidate count, warmup or limit")
    args.out.mkdir(parents=True, exist_ok=getattr(args, "resume", False))
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(args)


def _run(args):
    device = torch.device(args.device)
    model, identity = load_model(args, device)
    uv = UVData(args.doom_root, model.cfg, args.extra_bank)
    if uv.identity != identity["spec"]["data"]:
        raise ValueError("The current UV schedule or split differs from the checkpoint")
    pool = sites(uv, args.split)
    cases = pool[:args.limit]
    offline = not (args.swap or args.performance_only)
    info = dict(**identity, split=args.split, seed=args.seed, swap=args.swap, device=str(device),
                diagnostics=offline, budget_ms=args.budget_ms,
                hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                candidates=args.candidates, warmup=args.warmup, sites=[s.name for s in cases])
    if identity["spec"]["model"] in ("lewm", "actswm"):
        info["cem_round_sizes"] = model.round_sizes(args.candidates)
    if identity["spec"]["model"] == "lewam":
        info.update(flow_steps=model.flow_steps, action_backward_passes=model.refine_steps,
                    candidate_chunk_size=model.candidate_chunk_size,
                    legal_plans_scored=args.candidates * (1 + model.refine_steps))
    manifest = args.out / "identity.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != json.loads(json.dumps(info, allow_nan=False)):
            raise ValueError("Proposal identity mismatch")
    elif any(p.name not in {".lock", "identity.tmp"} for p in args.out.iterdir()):
        raise ValueError("Refusing to reuse an unidentified proposal folder")
    else:
        write_json(manifest, info)
    identity_hash = digest(manifest)
    complete = args.out / "complete.json"
    if complete.exists():
        done = json.loads(complete.read_text())
        if (done["identity"] != identity_hash or set(done["plans"]) != set(info["sites"])
                or any(digest(args.out / (name + ".json")) != sha for name, sha in done["plans"].items())):
            raise ValueError("Completed proposals have changed")
        return json.loads((args.out / "summary.json").read_text())

    timings, results, checksums = [], [], {}
    warmed = False
    for site in cases:
        seed = args.seed + int(site.session[:8], 16) + site.tick
        goal = site
        if args.swap:
            others = [s for s in pool if s.session != site.session]
            same = [s for s in others if s.level == site.level]
            choices = same or others
            goal = choices[seed % len(choices)]
        path = args.out / (site.name + ".json")
        if path.exists():
            record = _resume_site(path, identity_hash, site, goal, seed, args.candidates)
            if offline:
                selected = _selected(record, device)
        else:
            obs = uv.observation(site.segment, site.tick, device, goal_site=(goal.segment, goal.tick))
            if not warmed:
                for _ in range(args.warmup):
                    generate(model, obs, args.candidates, seed)
                warmed = True
            record, selected = generate(model, obs, args.candidates, seed)
            record.update(site=site.name, goal=goal.name, identity=identity_hash)
            write_json(path, dict(**record, checksum=_checksum(record)))
        checksums[site.name] = digest(path)
        timings.append(record["ms"])
        # Labels become available only after the decision has been persisted.
        if offline:
            f, a = uv.window(site.segment, site.tick)
            batch = make_batch(f[None], a[None], device)
            result = diagnostics(model, batch, selected, negatives(uv, pool, site, seed, device))
            results.append(result)
            write_json(args.out / (site.name + ".metrics.json"), result)
    summary = dict(count=len(cases), median_ms=float(np.median(timings)),
                   p95_ms=float(np.percentile(timings, 95)))
    if args.budget_ms is not None:
        summary.update(budget_ms=args.budget_ms, over_budget=float(np.mean(np.array(timings) > args.budget_ms)))
    if results:
        for key in results[0]:
            values = [r[key] for r in results if r[key] is not None]
            summary[key] = float(np.mean(values)) if values else None
    write_json(args.out / "summary.json", summary)
    write_json(complete, dict(identity=identity_hash, plans=checksums))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--require-step", type=int)
    parser.add_argument("--require-model")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="Reuse verified per-site proposals from the same experiment")
    parser.add_argument("--split", choices=("dev", "debug90"), default="dev")
    parser.add_argument("--candidates", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--refine-steps", type=int)
    parser.add_argument("--feedback", choices=("full", "action", "posthoc", "proposal"))
    parser.add_argument("--budget-ms", type=float)
    parser.add_argument("--performance-only", action="store_true",
                        help="Skip offline action diagnostics and negative sampling")
    parser.add_argument("--swap", action="store_true", help="Change only the target and score against the original")
    print(json.dumps(run(parser.parse_args())))


if __name__ == "__main__":
    main()
