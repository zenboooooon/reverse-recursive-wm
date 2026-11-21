"""Train the existing four-frame, nine-stage reverse WM, then freeze it to imitate the kart AI."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model import capacity

HERE = Path(__file__).resolve().parent
ACTION_NAMES = ("steer", "acceleration", "brake", "drift", "nitro", "fire", "rescue")
ARCH = dict(width=256, spatial_layers=2, temporal_layers=2, wm_hidden=128)
HISTORY = 4
SCHEMA = "stk-reverse-wm-inverse-v1"


def atomic_save(path, value):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def read_rgbd(rgb, depth, image_size=96):
    rgb, depth = np.asarray(rgb), np.asarray(depth)
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[-1] != 3 or depth.shape != rgb.shape[:-1]:
        raise ValueError("Expected uint8 RGB frames [N,H,W,3] and aligned depth [N,H,W]")
    if not np.isfinite(depth).all() or depth.min() < 0:
        raise ValueError("Depth must be finite and nonnegative")
    color = torch.from_numpy(np.ascontiguousarray(rgb)).permute(0, 3, 1, 2).float() / 255.0
    distance = torch.from_numpy(np.ascontiguousarray(depth, dtype=np.float32)).unsqueeze(1)
    frames = torch.cat((color, distance), dim=1)
    if frames.shape[-2:] != (image_size, image_size):
        frames = F.interpolate(frames, size=(image_size, image_size), mode="bilinear", align_corners=False)
    return frames


@dataclass
class Episode:
    frames: torch.Tensor
    actions: torch.Tensor
    description: dict
    progress: np.ndarray


def load_episodes(root, expected_files=None, image_size=96):
    splits = {"train": [], "dev": []}
    identities = {}
    trajectories = {}
    for meta in sorted(root.glob("*/meta.json")):
        desc = json.loads(meta.read_text())
        split = desc["split"]
        key = (desc["track"], desc["seed"])
        if key in identities and identities[key] != split:
            raise ValueError(f"Same track and seed in different splits: {key}")
        identities[key] = split
        if split not in splits:
            continue
        path = meta.with_name("data.npz")
        if expected_files is not None and path.relative_to(root).as_posix() not in expected_files:
            continue
        if tuple(desc["action_fields"]) != ACTION_NAMES or desc["physics_hz"] != 120 or desc["ticks_per_decision"] != 12:
            raise ValueError(f"Unsupported action order or decision cadence in {meta}")
        if desc["steps"] < 8:
            print(f"Skipping {meta.parent.name}: shorter than the minimum goal interval", flush=True)
            continue
        with np.load(path, allow_pickle=False) as data:
            images, depth = data["rgb"], data["depth"]
            actions = torch.from_numpy(data["actions"].copy()).float()
            # Rendering variation can give the same AI drive different pixels.
            trajectory = hashlib.sha256(data["tick_actions"].tobytes())
            progress = data["progress_m"]
            if progress.shape != (len(actions) + 1,) or not np.isfinite(progress).all():
                raise ValueError(f"Invalid track progress in {path}")
            trajectory.update(progress.tobytes())
            fingerprint = trajectory.hexdigest()
            if fingerprint in trajectories:
                if trajectories[fingerprint] != split:
                    raise ValueError(f"Identical driving trajectory in train and dev: {path}")
                print(f"Skipping duplicate AI trajectory {path.parent.name}", flush=True)
                continue
            trajectories[fingerprint] = split
            if len(images) != len(actions) + 1 or actions.shape != (len(images) - 1, 7):
                raise ValueError(f"Expected T actions and T+1 frames in {path}")
            if len(actions) < 8 or not torch.isfinite(actions).all():
                raise ValueError(f"Invalid action data in {path}")
            if (actions[:, 0].abs() > 1.001).any() or (actions[:, 1:] < 0).any() or (actions[:, 1:] > 1.001).any():
                raise ValueError(f"Action out of bounds in {path}")
            frames = torch.cat([read_rgbd(images[i:i+64], depth[i:i+64], image_size).half()
                                for i in range(0, len(images), 64)])
        desc = dict(split=split, track=desc["track"], seed=desc["seed"], file=path.relative_to(root).as_posix(),
                    sha256=capacity.sha256(path), trajectory_sha256=fingerprint, transitions=len(actions))
        splits[split].append(Episode(frames, actions, desc, progress))
    if not all(splits.values()):
        raise ValueError(f"Both train and dev episodes with data.npz and meta.json are required in {root}")
    if expected_files is not None:
        actual = {e.description["file"]:e.description["sha256"] for group in splits.values() for e in group}
        if actual != expected_files:
            raise ValueError("Frozen-model training/dev episode identity or contents changed")
    return splits


def intervals(episodes, rng, batch, balance_turns=False, fixed_gap=None, max_gap=None):
    result = []
    # A short segment after a relocation should not receive as much weight as a full lap.
    minimum = fixed_gap if fixed_gap is not None else 8
    weights = np.array([max(0, len(ep.actions) - minimum + 1) for ep in episodes], dtype=float)
    if not weights.any():
        raise ValueError(f"No uninterrupted window of {minimum} decisions in this split")
    choices = rng.choice(len(episodes), size=batch, p=weights / weights.sum())
    for choice in choices:
        ep = int(choice)
        actions = episodes[ep].actions
        gap = fixed_gap if fixed_gap is not None else minimum
        if fixed_gap is None and max_gap is None:
            gap = int(rng.integers(8, min(28, len(actions)) + 1))
        count = len(actions) - gap + 1
        candidates = None
        if balance_turns and rng.random() < 0.5:
            steering = actions[:count, 0].numpy()
            candidates = np.flatnonzero(steering > .15 if rng.random() < .5 else steering < -.15)
        start = int(rng.choice(candidates)) if candidates is not None and len(candidates) else int(rng.integers(count))
        if max_gap is not None:
            gap = int(rng.integers(minimum, min(max_gap, len(actions) - start) + 1))
        result.append((ep, start, start + gap))
    return result


def clipped_short_intervals(episodes, rng, batch, fixed_gap, max_gap=None):
    # Sample a start uniformly across eligible starts, respecting relocation boundaries.
    lengths = np.array([len(ep.frames)-1 for ep in episodes])
    counts = lengths - np.where(lengths >= fixed_gap, fixed_gap, 8) + 1
    if (counts <= 0).any():
        raise ValueError("Video segments must contain at least 8 transitions")
    choices = rng.choice(len(episodes), size=batch, p=counts/counts.sum())
    samples = []
    for ep in choices:
        t = int(rng.integers(counts[ep]))
        samples.append((int(ep), t, min(t + fixed_gap, int(lengths[ep]))))
    return samples


def pack(episodes, endpoints, frame_bank=None):
    unique, windows, masks = {}, [], []
    for ep, t in endpoints:
        history = range(t - HISTORY + 1, t + 1)
        windows.append([unique.setdefault((ep, j), len(unique)) if j >= 0 else 0 for j in history])
        masks.append([j >= 0 for j in history])
    if frame_bank is None:
        frames = torch.stack([episodes[ep].frames[t] for ep, t in unique])
    else:
        bank, offsets = frame_bank
        indices = torch.tensor([offsets[ep] + t for ep, t in unique], device=bank.device)
        frames = bank.index_select(0, indices)
    return frames, torch.tensor(windows), torch.tensor(masks)


def wm_batch(episodes, samples, intermediate_stages=capacity.SCHEDULE[:-1], frame_bank=None):
    now = [(ep, t) for ep, t, _ in samples]
    goals = [(ep, g) for ep, _, g in samples]
    teachers = []
    for ep, t, g in samples:
        teachers.extend((ep, max(t + 2, t + ((g - t) * p + 50) // 100)) for p in intermediate_stages)
        teachers.append((ep, t + 2))
    return (*pack(episodes, now + goals, frame_bank), *pack(episodes, teachers, frame_bank))


class DirectWM(nn.Module):
    """Map current and goal context directly to the t+2 latent in a single pass."""
    def __init__(self, width, hidden):
        super().__init__()
        self.hidden = hidden
        self.net = nn.Sequential(nn.Linear(2 * width, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, width))

    def unroll(self, current, goal):
        return self.net(torch.cat((current, goal), dim=-1)).unsqueeze(1)


class DirectNineWM(capacity.ReverseWM):
    """Reuse the shared MLP, making each raw output the next endpoint."""
    def predict_stage(self, current, endpoint, stage_index):
        features = torch.cat((current, endpoint, endpoint - current), dim=-1)
        return self.midpoint(features)


class OriginalGoalWM(capacity.ReverseWM):
    """Condition every residual on the original goal as well as the evolving endpoint."""
    def __init__(self, width, hidden):
        super().__init__(width, hidden)
        old = self.midpoint[0]
        expanded = nn.Linear(4 * width, hidden)
        with torch.no_grad():
            expanded.weight[:, :3*width].copy_(old.weight)
            expanded.weight[:, 3*width:].zero_()
            expanded.bias.copy_(old.bias)
        self.midpoint[0] = expanded

    def predict_stage(self, current, endpoint, stage_index, original_goal):
        features = torch.cat((current, endpoint, endpoint - current, original_goal), dim=-1)
        return torch.lerp(current, endpoint, self.fractions[stage_index]) + self.midpoint(features)

    def unroll(self, current, goal):
        endpoint = goal
        stages = []
        for stage in range(len(self.schedule)):
            endpoint = self.predict_stage(current, endpoint, stage, goal)
            stages.append(endpoint)
        return torch.stack(stages, dim=1)


def make_model(architecture, seed=0, wm_type="recursive", recurrent_steps=9):
    image_size = architecture.get("image_size", 96)
    # Keep all native pixels and the original 8x8 patches for nondivisible sizes.
    padding = -image_size % 8
    model = capacity.CapacityModel(**{**architecture, "image_size":image_size + padding}, seed=seed)
    if padding:
        for encoder in (model.encoder, model.target_encoder):
            encoder.config = replace(encoder.config, image_size=image_size)
            encoder.spatial = nn.Sequential(nn.ReplicationPad2d((0, padding, 0, padding)), encoder.spatial)

    if wm_type in ("mlp", "mlp9", "original_goal"):
        wm_class = {"mlp9": DirectNineWM, "mlp": DirectWM, "original_goal": OriginalGoalWM}[wm_type]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 17019)
            model.wm = wm_class(architecture["width"], architecture["wm_hidden"])
    elif wm_type != "recursive":
        raise ValueError(f"Unexpected WM type {wm_type}")
    if wm_type != "mlp":
        if recurrent_steps not in (3, 5, 7, 9):
            raise ValueError("Expected 3, 5, 7, or 9 recurrent applications")
        schedule = tuple(round(100 - 99*i/recurrent_steps) for i in range(1, recurrent_steps + 1))
        model.wm.schedule = schedule
        model.wm.fractions = tuple(p/q for p, q in zip(schedule, (100, *schedule[:-1])))
    return model


def new_inverse(width=256):
    return nn.Sequential(nn.Linear(2 * width, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 7))


def action_values(raw):
    return torch.cat((raw[:, :1].tanh(), raw[:, 1:2].sigmoid(), (raw[:, 2:] >= 0).float()), dim=1)


@torch.no_grad()
def latent_cache(model, episodes, device):
    result = []
    for episode in episodes:
        spatial = model._spatial(model.encoder, episode.frames, 16, device)
        end = torch.arange(len(spatial), device=device)
        window = end[:, None] + torch.arange(-3, 1, device=device)
        result.append(model._contexts(model.encoder, spatial, window.clamp_min(0), window >= 0, 64).float())
    return result


def policy_features(model, current, goal, stage="inverse"):
    """Keep both policies' observations and action-head shape identical."""
    if stage == "current_bc":
        target = torch.zeros_like(current)
    elif stage == "direct_bc":
        target = goal
    elif stage == "inverse":
        target = model.wm.unroll(current, goal)[:, -1]
    else:
        raise ValueError(f"Unknown policy stage: {stage}")
    return torch.cat((current, target), dim=-1)


def goal_endpoints(episodes, samples, references, use_reference, goal_steps, sampled_reference=False):
    goals = []
    for j, (i, t, g) in enumerate(samples):
        if goal_steps is not None:
            g = t + goal_steps
        if references is not None and (use_reference is None or use_reference[j] or g >= len(episodes[i].frames)):
            envelope, _ = references[episodes[i].description["track"]]
            first_passage = np.searchsorted(envelope, episodes[i].progress[t], side="left")
            goals.append((True, i, min(first_passage + ((g - t) if sampled_reference else (goal_steps or 16)), len(envelope) - 1)))
        else:
            goals.append((False, i, min(g, len(episodes[i].frames) - 1)))
    return goals


def inverse_batch(model, episodes, cache, samples, references=None, use_reference=None, stage="inverse", goal_steps=None, sampled_reference=False):
    current = torch.stack([cache[i][t] for i, t, _ in samples])
    goal_rows = goal_endpoints(episodes, samples, references, use_reference, goal_steps, sampled_reference)
    goal = torch.stack([(references[episodes[i].description["track"]][1] if ref else cache[i])[t]
                        for ref, i, t in goal_rows])
    truth = torch.stack([episodes[i].actions[t] for i, t, _ in samples]).to(current.device)
    return policy_features(model, current, goal, stage), truth


def inverse_loss(raw, truth):
    steer = F.smooth_l1_loss(raw[:, 0].tanh(), truth[:, 0], beta=.1)
    accel = F.smooth_l1_loss(raw[:, 1].sigmoid(), truth[:, 1], beta=.1)
    buttons = F.binary_cross_entropy_with_logits(raw[:, 2:], truth[:, 2:])
    return steer + accel + buttons


class STKPolicy:
    def __init__(self, model, inverse, device, stage="inverse"):
        self.stage = stage
        self.model, self.inverse, self.device = model, inverse, torch.device(device)

    @classmethod
    def load(cls, checkpoint_path, device="cpu"):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["schema"] != SCHEMA or checkpoint["stage"] not in ("inverse", "direct_bc", "current_bc"):
            raise ValueError("Expected a trained SuperTuxKart inverse-policy checkpoint")
        model = make_model(checkpoint["architecture"], wm_type=checkpoint.get("wm_type", "recursive"),
                           recurrent_steps=checkpoint.get("recurrent_steps", 9))
        model.load_state_dict(checkpoint["model"])
        inverse = new_inverse(model.width)
        inverse.load_state_dict(checkpoint["inverse"])
        policy = cls(model.to(device).eval(), inverse.to(device).eval(), device, checkpoint["stage"])
        policy.lookahead = checkpoint.get("reference_lookahead_steps", 16)
        return policy

    @torch.inference_mode()
    def act(self, current_rgb, current_depth, goal_rgb, goal_depth):
        windows, masks = [], []
        histories = [(current_rgb, current_depth)]
        if self.stage != "current_bc":
            histories.append((goal_rgb, goal_depth))
        for rgb, depth in histories:
            frames = read_rgbd(rgb, depth, self.model.encoder.config.image_size)
            if not 1 <= len(frames) <= 4:
                raise ValueError("A history contains one to four consecutive frames")
            windows.append(torch.cat([frames[:1].expand(4 - len(frames), -1, -1, -1), frames]))
            masks.append(torch.arange(4) >= 4 - len(frames))
        latents = self.model.encoder(torch.stack(windows).to(self.device), torch.stack(masks).to(self.device))
        features = policy_features(self.model, latents[:1], latents[1:], self.stage)
        return action_values(self.inverse(features))[0].cpu().numpy()


def train(args, expected_files=None, cache_frames=False, video_splits=None):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "policy.pt").exists() or (root / "config.json").exists():
        raise FileExistsError(f"Choose a new training output directory: {root}")
    image_size = getattr(args, "image_size", 96)
    architecture = {**ARCH, "image_size":image_size}
    splits = video_splits if video_splits is not None else load_episodes(args.data, expected_files, image_size)
    train_set, dev_set = splits["train"], splits["dev"]
    model = make_model(architecture, args.seed, args.wm_type, args.recurrent_steps).to(device)
    intermediate = () if args.wm_type == "mlp" else model.wm.schedule[:-1]
    config = {"schema": SCHEMA, "architecture": architecture, "action_names": ACTION_NAMES,
              "history": 4, "intermediate_target_percentages": intermediate, "wm_type": args.wm_type, "terminal_target": "t+2",
              "inverse_reference_fraction": args.reference_fraction,
              "inverse_reference_lookahead": args.goal_steps or (min(100, args.max_goal_steps) if args.max_goal_steps else 16),
              "goal_gap_decisions": [args.goal_steps, args.goal_steps] if args.goal_steps else [8, args.max_goal_steps or 28], "inverse_input": "current latent and final predicted latent",
              "arguments": {k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
              "episodes": {s: [ep.description for ep in group] for s,group in splits.items()},
              "source_sha256": {name: capacity.sha256(HERE / name)
                                for name in ("train.py", "model/capacity.py", "model/encoder.py")}}
    config["arguments"].update(data=os.path.relpath(args.data, root), output=".")
    (root / "config.json").write_text(json.dumps(config, indent=2))
    optimizer = torch.optim.Adam([{"params": model.encoder.parameters(), "lr": 3e-5},
                                  {"params": model.wm.parameters(), "lr": 1e-3}])
    if video_splits is not None:
        config["goal_gap_decisions"] = [8,args.goal_steps]
        config["short_segment_rule"] = "use the remaining frames only in segments shorter than the nominal gap"
        (root/"config.json").write_text(json.dumps(config,indent=2))
    sample_world = clipped_short_intervals if video_splits is not None else intervals
    dev_rng = np.random.default_rng(376653)
    dev_batches = [wm_batch(dev_set, sample_world(dev_set, dev_rng, args.world_batch, fixed_gap=args.goal_steps, max_gap=args.max_goal_steps), intermediate) for _ in range(4)]
    def dev_world():
        model.eval()
        with torch.no_grad():
            loss = np.mean([float(model.losses(batch)["video_stage"]) for batch in dev_batches])
        return float(loss)
    before = dev_world()
    print(f"wm start dev_stage={before:.5f}", flush=True)
    model.train()
    drive_ids = [f"{e.description['track']}/seed{e.description['seed']}" for e in train_set]
    frame_bank = None
    if cache_frames:
        offsets = np.cumsum([0] + [len(ep.frames) for ep in train_set[:-1]]).tolist()
        frame_bank = torch.cat([ep.frames for ep in train_set]).to(device), offsets
    world_draws = Counter()
    gap_counts = Counter()
    for step in range(1, args.world_updates + 1):
        samples = sample_world(train_set, rng, args.world_batch, fixed_gap=args.goal_steps, max_gap=args.max_goal_steps)
        gap_counts.update(g-t for _,t,g in samples)
        world_draws.update(drive_ids[i] for i, _, _ in samples)
        batch = wm_batch(train_set, samples, intermediate, frame_bank)
        loss = model.losses(batch, online_microbatch=32, target_microbatch=32)
        optimizer.zero_grad(set_to_none=True)
        loss["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        model.update_target()
        if step % 20 == 0 or step == args.world_updates:
            print(f"wm {step}/{args.world_updates} video_stage={float(loss['video_stage'].detach()):.5f}", flush=True)
    after = dev_world()
    model.eval().requires_grad_(False)
    base = {"schema":SCHEMA, "recurrent_steps":len(intermediate)+1, "wm_type":args.wm_type, "architecture":architecture, "model":model.state_dict(), "world_updates":args.world_updates,
            "reference_lookahead_steps":config["inverse_reference_lookahead"]}
    atomic_save(root / "world.pt", {**base, "stage":"world"})
    stats = dict(world_dev_stage_loss_before=before, world_dev_stage_loss_after=after,
                 world_gap_counts=dict(sorted(gap_counts.items())), world_samples_by_drive=dict(sorted(world_draws.items())))
    if video_splits is not None:
        (root/"world_training.json").write_text(json.dumps(stats,indent=2))
        return
    train_head(model, train_set, dev_set, rng, args, root, device, base, stats)


def train_head(model, train_set, dev_set, rng, args, root, device, base, metadata, stage="inverse", joint_wm=False, save_final=False):
    drive_ids = [f"{ep.description['track']}/seed{ep.description['seed']}" for ep in train_set]
    inverse_draws = Counter()
    cache = latent_cache(model, train_set, device)
    dev_cache = latent_cache(model, dev_set, device)
    references = {}
    for ep, latents in zip(train_set, cache):
        references.setdefault(ep.description["track"], (np.maximum.accumulate(ep.progress), latents))
    if any(e.description["track"] not in references for e in dev_set) and args.reference_fraction > 0:
        raise ValueError("Goal-conditioned dev tracks require a training reference lap")
    max_gap = getattr(args, "max_goal_steps", None)
    dev_rng = np.random.default_rng(62401)
    samples = [(ep, t, t + int(dev_rng.integers(8, min(max_gap, len(e.actions)-t)+1)) if max_gap
                else min(len(e.actions), t + (args.goal_steps or 16))) for ep, e in enumerate(dev_set)
               for t in range(len(e.actions) - 7)]
    dev_feats, truth = zip(*(inverse_batch(model, dev_set, dev_cache, samples[i:i+256],
                                           references if args.reference_fraction > 0 else None, stage="direct_bc" if joint_wm else stage, goal_steps=args.goal_steps, sampled_reference=bool(max_gap))
                            for i in range(0, len(samples), 256)))
    dev_feats, truth = torch.cat(dev_feats), torch.cat(truth)
    inverse = new_inverse(model.width).to(device)
    params = list(inverse.parameters())
    if joint_wm:
        if stage != "inverse":
            raise ValueError("Joint WM training requires inverse dynamics")
        model.wm.train().requires_grad_(True)
        params.extend(model.wm.parameters())
    optimizer = torch.optim.AdamW(params, lr=5e-4)
    best, best_step, history = float("inf"), 0, []
    for step in range(1, args.inverse_updates + 1):
        samples = intervals(train_set, rng, args.inverse_batch, balance_turns=True, max_gap=max_gap)
        inverse_draws.update(drive_ids[i] for i, _, _ in samples)
        features, actions = inverse_batch(model, train_set, cache, samples, references,
                                          rng.random(len(samples)) < args.reference_fraction, stage, args.goal_steps, sampled_reference=bool(max_gap))
        raw = inverse(features)
        loss = inverse_loss(raw, actions)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.)
        optimizer.step()
        if step % 100 == 0 or step == args.inverse_updates:
            with torch.no_grad():
                if joint_wm:
                    current, goal = dev_feats.chunk(2, dim=-1)
                    dev = inverse(policy_features(model, current, goal, stage))
                else:
                    dev = inverse(dev_feats)
                mae = (action_values(dev) - truth).abs().mean(0).cpu().tolist()
                score = float(inverse_loss(dev, truth))
            history.append(dict(step=step, loss=score, mae=mae))
            print(f"inverse {step}/{args.inverse_updates} dev_loss={score:.5f} steer_mae={mae[0]:.5f}", flush=True)
            if score < best:
                best, best_step = score, step
                atomic_save(root / "policy.pt", {**base, "model":model.state_dict(), "stage":stage, "inverse":inverse.state_dict(),
                                                 "inverse_update":step})
    if joint_wm or save_final:
        atomic_save(root / "policy_final.pt", {**base, "model":model.state_dict(), "stage":stage,
                    "inverse":inverse.state_dict(), "inverse_update":args.inverse_updates})
    summary = {**metadata, "selected_inverse_update":best_step,
               "inverse_samples_by_drive":dict(sorted(inverse_draws.items())),
               "dev_samples":len(truth), "inverse_dev":history, "checkpoint_sha256":capacity.sha256(root / "policy.pt")}
    (root / "training.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=HERE / "runs/pilot")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--world-batch", type=int, default=4)
    parser.add_argument("--world-updates", type=int, default=120)
    parser.add_argument("--inverse-batch", type=int, default=96)
    parser.add_argument("--inverse-updates", type=int, default=1200)
    parser.add_argument("--recurrent-steps", choices=(3,5,7,9), type=int, default=9)
    parser.add_argument("--wm-type", choices=["recursive","mlp","mlp9","original_goal"], default="recursive")
    horizons = parser.add_mutually_exclusive_group()
    horizons.add_argument("--max-goal-steps", type=int, help="Sample goals from 8 decisions through this cap, within the segment")
    horizons.add_argument("--goal-steps", type=int, help="Fixed goal horizon in 10 Hz decisions for WM and control")
    parser.add_argument("--reference-fraction", type=float, default=.5,
                        help="Fraction of inverse samples given goals from the track's first training reference lap")
    args = parser.parse_args()
    if min(args.threads, args.world_batch, args.world_updates, args.inverse_batch, args.inverse_updates) < 1:
        parser.error("Batch sizes, update counts and CPU threads must be positive")
    if not 0 <= args.reference_fraction <= 1:
        parser.error("reference fraction must be in [0,1]")
    if args.goal_steps is not None and args.goal_steps < 2:
        parser.error("Goal horizon must be at least two decisions")
    if args.max_goal_steps is not None and args.max_goal_steps < 8:
        parser.error("Variable horizon must allow at least eight decisions")
    train(args)
