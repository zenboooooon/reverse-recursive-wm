"""Train the STK encoder, recursive WM and action head together from random initialization."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from train import (SCHEMA, atomic_save, clipped_short_intervals, goal_endpoints, intervals,
                   inverse_loss, load_episodes, make_model, new_inverse, pack, policy_features, read_rgbd, wm_batch)
from model.capacity import sha256
from validation import validate


ACTION_WEIGHT = 5.0


def record_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def video_episode(root, record, image_size=96):
    path = root / record["file"]
    if sha256(path) != record["sha256"]:
        raise ValueError(f"Video episode contents changed: {path}")
    with np.load(path, allow_pickle=False) as archive:
        rgb, depth = archive["rgb"], archive["depth"]
    assert len(rgb) == record["transitions"] + 1
    frames = torch.cat([read_rgbd(rgb[i:i+64], depth[i:i+64], image_size).half() for i in range(0, len(rgb), 64)])
    return SimpleNamespace(description=record, frames=frames)


def action_encoder_output(latents, scale):
    if scale == 0:
        return latents.detach()
    if scale != 1:
        latents.register_hook(lambda gradient: gradient * scale)
    return latents


def action_backward(model, head, episodes, references, rng, cfg, bank, weight, encoder_scale, microbatch=32):
    samples = intervals(episodes, rng, cfg.inverse_batch, balance_turns=True)
    mask = rng.random(len(samples)) < cfg.reference_fraction
    endpoints = goal_endpoints(episodes, samples, references, mask, cfg.goal_steps)
    goals = [(references[episodes[i].description["track"]][1] if ref else i, t)
             for ref, i, t in endpoints]
    device = next(head.parameters()).device
    mean_loss = torch.zeros((), device=device)
    for start in range(0, len(samples), microbatch):
        chunk = samples[start:start + microbatch]
        now = [(i, t) for i, t, _ in chunk]
        frames, windows, valid = pack(episodes, now + goals[start:start + len(chunk)], bank)
        frames = frames.to(device)
        truth = torch.stack([episodes[i].actions[t] for i, t in now]).to(frames.device)
        with torch.autocast(frames.device.type, dtype=torch.bfloat16, enabled=frames.is_cuda):
            spatial = model.encoder.spatial(frames.float())
            z = model.encoder.from_spatial(spatial[windows.to(frames.device)], valid.to(frames.device))
            z = action_encoder_output(z, encoder_scale)
            raw = head(policy_features(model, *z.chunk(2), "inverse"))
        loss = inverse_loss(raw.float(), truth)
        fraction = len(chunk) / len(samples)
        (weight * fraction * loss).backward()
        mean_loss += loss.detach() * fraction
    return samples, mean_loss


def fit(n, seed, weight=ACTION_WEIGHT, encoder_scale=1., *, source_path, output_root,
        data_root, label_seeds, device=None, action_microbatch=32, world_microbatch=32,
        resumable=False, cpu_frame_bank=False, updates=8000, validation_interval=100, resume_interval=500):
    """Fit one seed using the ordered episode manifest and its fixed set of labeled drives."""
    if min(updates, validation_interval, resume_interval, action_microbatch, world_microbatch) < 1:
        raise ValueError("Update counts, validation intervals and microbatch sizes must be positive")
    if resume_interval % validation_interval:
        raise ValueError("Resume intervals must be a multiple of the validation interval")
    source = json.loads(Path(source_path).read_text())
    all_ids = {r["seed"] for r in source["episodes"]["train"]}
    ids = set(label_seeds)
    if len(ids) != n or not ids <= all_ids:
        raise ValueError(f"Expected {n} labeled drives drawn from the training episodes")
    for rows in source["episodes"].values():
        for row in rows:
            file = Path(row["file"])
            if file.is_absolute() or len(file.parts) != 2 or file.name != "data.npz" or file.parts[0] == "..":
                raise ValueError(f"Expected an episode-relative file ID: {file}")
    out = Path(output_root) / f"labels_{n}" / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    data_root = Path(data_root)
    args = source["arguments"]
    args.update(seed=seed, inverse_updates=updates, output=".", data=os.path.relpath(data_root, out))
    if device is not None:
        args["device"] = str(device)
    cfg = argparse.Namespace(**args)
    if min(cfg.world_batch, cfg.inverse_batch, cfg.threads) < 1:
        raise ValueError("Expected positive batch sizes and thread count")
    run_spec = dict(architecture=source["architecture"], seed=seed, label_seeds=sorted(ids),
                    episodes=source["episodes"], action_weight=weight, encoder_scale=encoder_scale,
                    wm_type=cfg.wm_type, recurrent_steps=cfg.recurrent_steps, goal_steps=cfg.goal_steps,
                    reference_fraction=cfg.reference_fraction, world_batch=cfg.world_batch, inverse_batch=cfg.inverse_batch,
                    action_microbatch=action_microbatch, world_microbatch=world_microbatch,
                    updates=updates, validation_interval=validation_interval)
    signature = hashlib.sha256(json.dumps(run_spec, sort_keys=True).encode()).hexdigest()
    # A second launcher can target the same seed without touching a live checkpoint.
    with (out / ".train.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another training process owns {out}") from exc
        config_path = out / "config.json"
        if config_path.is_file():
            saved = json.loads(config_path.read_text())
            if saved.get("training_signature") != signature:
                raise ValueError(f"Output belongs to a different training configuration: {out}")
        if (out / "training.json").is_file():
            if not all((out / f).is_file() for f in ("config.json", "policy.pt", "policy_final.pt")):
                raise ValueError(f"Missing files in completed training output: {out}")
            return
        if (out / "resume.pt").is_file() and not resumable:
            raise ValueError(f"Choose a new output or enable resume for {out}")
        _fit(source, cfg, data_root, out, ids, weight, encoder_scale, action_microbatch,
             world_microbatch, resumable, cpu_frame_bank, validation_interval, resume_interval, signature)


def _fit(source, cfg, data_root, out, ids, weight, encoder_scale, action_microbatch, world_microbatch,
         resumable, cpu_frame_bank, validation_interval, resume_interval, signature):
    seed, updates = cfg.seed, cfg.inverse_updates
    image_size = source["architecture"]["image_size"]
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(seed)
    device = torch.device(cfg.device)
    manifest = {**source["episodes"], "train": [r for r in source["episodes"]["train"] if r["seed"] in ids]}
    data = load_episodes(data_root, {r["file"]: r["sha256"] for rows in manifest.values() for r in rows}, image_size)
    train = data["train"]
    refs = {}
    for i, ep in enumerate(train):
        refs.setdefault(ep.description["track"], (np.maximum.accumulate(ep.progress), i))
    video_manifest = source["episodes"]["train"]
    labeled = {ep.description["file"]: ep for ep in train}
    videos = [labeled[r["file"]] if r["file"] in labeled else video_episode(data_root, r, image_size) for r in video_manifest]
    video_ids = [ep.description["seed"] for ep in videos]
    offsets = np.cumsum([0] + [len(ep.frames) for ep in videos[:-1]]).tolist()
    by_file = {r["file"]: offset for r, offset in zip(video_manifest, offsets)}
    frames = torch.cat([ep.frames for ep in videos]).to("cpu" if cpu_frame_bank else device)
    video_bank = frames, offsets
    action_bank = frames, [by_file[ep.description["file"]] for ep in train]
    model = make_model(source["architecture"], seed, cfg.wm_type, cfg.recurrent_steps).to(device)
    head = new_inverse(model.width).to(device)
    params = list(model.encoder.parameters()) + list(model.wm.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": 3e-5},
                                   {"params": model.wm.parameters()}, {"params": head.parameters()}], lr=5e-4)
    rng_action = np.random.default_rng(seed)
    rng_video = np.random.default_rng(seed)
    source.update(training_signature=signature, episodes=manifest, initialization="random", training="simultaneous",
                  action_encoder_grad_scale=encoder_scale, video_train=video_manifest, wm_loss_weight=1., action_loss_weight=weight,
                  objective=f"original WM loss + {weight:g} * action loss", encoder_lr=3e-5, wm_lr=5e-4, head_lr=5e-4)
    base = dict(schema=SCHEMA, architecture=source["architecture"], stage="inverse",
                recurrent_steps=cfg.recurrent_steps, wm_type=cfg.wm_type, reference_lookahead_steps=cfg.goal_steps)
    before = {name: next(module.parameters()).detach().clone()
              for name, module in [("encoder", model.encoder), ("wm", model.wm), ("head", head)]}
    vid_counts, action_counts, history = Counter(), Counter(), []
    best, best_step = float("inf"), 0
    drive_ids = [ep.description["seed"] for ep in train]
    running = torch.zeros(2, device=device)
    start_step = 0
    resume_path = out / "resume.pt"
    if resumable and resume_path.exists():
        with torch.serialization.safe_globals([Counter]):
            state = torch.load(resume_path, map_location="cpu", weights_only=True)
        if (state["architecture"] != source["architecture"] or state["seed"] != seed or
                state.get("training_signature", signature) != signature):
            raise ValueError("Resume state has a different seed, architecture or training specification")
        model.load_state_dict(state["model"])
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        rng_action.bit_generator.state = state["rng_action"]
        rng_video.bit_generator.state = state["rng_video"]
        vid_counts, action_counts = state["counts"]
        start_step, history, best, best_step = state["progress"]
        if not 0 < start_step <= updates or history[-1]["step"] != start_step:
            raise ValueError(f"Inconsistent update boundary in {resume_path}")
        if start_step == updates:
            atomic_save(out / "policy_final.pt", {**base, "model": model.state_dict(),
                        "inverse": head.state_dict(), "inverse_update": updates, "world_updates": updates})
        # Restore the selected policy from the same durable training boundary.
        atomic_save(out / "policy.pt", state["selected"])
        del state
    record_json(out / "config.json", source)
    last_validation = start_step
    for step in range(start_step + 1, updates + 1):
        model.train()
        head.train()
        optimizer.zero_grad(set_to_none=True)
        draws = clipped_short_intervals(videos, rng_video, cfg.world_batch, cfg.goal_steps)
        vid_counts.update(video_ids[i] for i, _, _ in draws)
        batch = wm_batch(videos, draws, model.wm.schedule[:-1], video_bank)
        wm_loss = model.losses(batch, online_microbatch=world_microbatch, target_microbatch=world_microbatch)["total"]
        wm_loss.backward()
        actions, action_loss = action_backward(model, head, train, refs, rng_action, cfg, action_bank, weight, encoder_scale, action_microbatch)
        running += torch.stack((wm_loss.detach(), action_loss))
        action_counts.update(drive_ids[i] for i, _, _ in actions)
        torch.nn.utils.clip_grad_norm_(params, 1.)
        optimizer.step()
        model.update_target()
        if step % validation_interval == 0 or step == updates:
            score = validate(model, head, train, data["dev"], refs, cfg, device, "inverse")
            if not np.isfinite(score):
                raise ValueError(f"Nonfinite validation loss at {step}")
            wm_avg, action_avg = (running / (step - last_validation)).tolist()
            last_validation = step
            history.append(dict(step=step, loss=score, wm_train_loss=wm_avg, action_train_loss=action_avg,
                                weighted_train_loss=wm_avg + weight * action_avg))
            running.zero_()
            checkpoint = {**base, "model": model.state_dict(), "inverse": head.state_dict(),
                          "inverse_update": step, "world_updates": step}
            if score < best:
                best, best_step = score, step
                atomic_save(out / "policy.pt", checkpoint)
            if step == updates:
                atomic_save(out / "policy_final.pt", checkpoint)
            if resumable and (step % resume_interval == 0 or step == validation_interval or step == updates):
                selected = torch.load(out / "policy.pt", weights_only=True, map_location="cpu")
                atomic_save(resume_path, dict(training_signature=signature, seed=seed, architecture=source["architecture"], model=model.state_dict(),
                            head=head.state_dict(), optimizer=optimizer.state_dict(), selected=selected,
                            rng_action=rng_action.bit_generator.state, rng_video=rng_video.bit_generator.state,
                            counts=(vid_counts, action_counts), progress=(step,history,best,best_step)))
                del selected
            print(f"joint {step}/{updates} dev_loss={score:.5f}", flush=True)
    changes = {name: float((next(module.parameters()).detach() - before[name]).norm())
               for name, module in [("encoder", model.encoder), ("wm", model.wm), ("head", head)]}
    if updates == 8000 and (set(action_counts) != ids or set(vid_counts) != set(video_ids)):
        raise ValueError("The 8,000-update run did not cover every configured drive")
    if not all(np.isfinite(x) and x > 0 for x in changes.values()):
        raise ValueError("Expected a finite parameter change for encoder, world model and head")
    record_json(out / "training.json", dict(selected_inverse_update=best_step, inverse_dev=history,
                world_samples_by_drive=dict(vid_counts),
                inverse_samples_by_drive={f"lighthouse/seed{i}": v for i, v in action_counts.items()},
                parameter_delta_norms=changes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--label-seeds", nargs="+", required=True, type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--encoder-scale", type=float, choices=(0., .5, 1.), default=1.)
    parser.add_argument("--action-weight", type=float, default=ACTION_WEIGHT)
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    fit(len(a.label_seeds), a.seed, a.action_weight, a.encoder_scale, source_path=a.source,
        output_root=a.output, data_root=a.data, label_seeds=a.label_seeds,
        resumable=a.resume, device=a.device)
