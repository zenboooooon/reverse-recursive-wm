"""Doom E1 UV banks and training-only counterfactual branches."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import zlib

import numpy as np
import torch

from .common import Batch, Config, Inputs, encode_actions


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def check_split(train, episodes):
    held = [r for r in episodes if r["category"] == "UV Max" and r["split"] != "train"]
    for field in ("session", "demo_sha256"):
        if {r[field] for r in train}.intersection(r[field] for r in held):
            raise ValueError(f"UV Max dev/test overlap in {field}")
    catalog = {r["id"]: r for r in episodes}
    if len(catalog) != len(episodes) or len({r["id"] for r in train}) != len(train):
        raise ValueError("Ambiguous segment identifiers")
    for r in train:
        ref = catalog[r["id"]]
        for field in ("demo_sha256", "session", "frames", "incoming_command_offset"):
            if r[field] != ref[field]:
                raise ValueError(f"Training manifest mismatch for {r['id']} ({field})")


def _decode(index, data, ticks, channels):
    """Match uvmax_sensors.Frames + e1_fixed10_sensors.decode_window byte for byte."""
    import cv2
    out = np.zeros((len(ticks), channels, 192, 192), np.uint8)
    for j, i in enumerate(ticks):
        a, b, c = index[i]
        rgb = cv2.imdecode(data[a:b], cv2.IMREAD_COLOR)[:, :, ::-1]
        out[j, :3, 24:168] = cv2.resize(rgb, (192, 144), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)
        if channels == 5:
            aux = np.frombuffer(zlib.decompress(data[b:c]), np.uint8)
            n = 196 * 147
            dm = np.stack((aux[:n], np.unpackbits(aux[n:], count=n) * 255), -1).reshape(147, 196, 2)
            out[j, 3:, 24:168] = cv2.resize(
                dm, (192, 144), interpolation=cv2.INTER_NEAREST_EXACT).transpose(2, 0, 1)
    return out


class UVData:
    """The original deterministic schedule indexes train.jsonl, never episodes.jsonl."""
    def __init__(self, root: Path, cfg: Config, extra_bank: Path | None = None):
        self.root = root.resolve()
        self.cfg = cfg
        self.extra_bank = extra_bank
        folder = self.root / "runs/axes_uv"
        self.train = read_rows(folder / "train.jsonl")
        episodes = read_rows(folder / "episodes.jsonl")
        check_split(self.train, episodes)
        self.catalog = {r["id"]: r for r in episodes}
        self.plan = np.load(folder / "schedule.npy", mmap_mode="r")
        if self.plan.ndim != 2 or self.plan.shape[1] != 2 or not np.issubdtype(self.plan.dtype, np.integer):
            raise ValueError("Expected a two-column segment/tick schedule")
        if self.plan[:, 0].min() < 0 or self.plan[:, 0].max() >= len(self.train):
            raise ValueError("Schedule outside training manifest")
        self.identity = {p: digest(folder / p) for p in ("episodes.jsonl", "train.jsonl", "schedule.npy")}

    def __len__(self):
        return len(self.plan)

    @lru_cache(maxsize=32)
    def _bank(self, key):
        r = self.catalog[key]
        source = Path(r["bank_path"])
        if source.name == "uvmax_e1_rgbdm196":
            source = self.root / "data" / source.name
        elif self.extra_bank is not None:
            source = self.extra_bank
        stem = source / r["demo_sha256"] / key
        index = np.load(stem.with_suffix(".npy"))
        raw = np.memmap(stem.with_suffix(".pack"), mode="r", dtype=np.uint8)
        if index.shape != (r["frames"], 3):
            raise ValueError(f"Frame index does not match manifest for {key}")
        return index, raw

    @lru_cache(maxsize=64)
    def _commands(self, key):
        r = self.catalog[key]
        demo = r["demo_sha256"]
        path = self.root / "data/dsda_human_multimap/commands" / demo[:2] / (demo + ".npz")
        begin = r["incoming_command_offset"]
        cut = slice(begin, begin + r["frames"])
        with np.load(path) as f:
            a = np.column_stack([f[k][cut] for k in ("forward", "side", "angleturn", "button_flags")])
            return a.astype(np.int32), f["valid"][cut]

    def commands(self, key, ticks):
        native, valid = self._commands(key)
        indices = ticks[:, None] + np.arange(-3, 1)
        if indices.min() < 0 or indices.max() >= len(valid) or not valid[indices].all():
            raise ValueError(f"Invalid incoming command for {key}")
        return native[indices]

    def __getitem__(self, index):
        i, t = self.plan[index]
        return self.window(self.train[i]["id"], int(t))

    def window(self, key, t):
        ticks = t + np.arange(-3, self.cfg.horizon + 1) * 4
        commands = self.commands(key, ticks)
        return _decode(*self._bank(key), ticks, self.cfg.channels), commands

    def observation(self, key, t, device, *, goal_site=None) -> Inputs:
        """The planning path decodes just five frames and indexes only executed commands."""
        ticks = t + np.arange(-3, 1) * 4
        past = self.commands(key, ticks)
        frames = _decode(*self._bank(key), ticks, self.cfg.channels)
        goal_key, goal_t = goal_site or (key, t)
        goal_tick = goal_t + 4 * self.cfg.horizon
        if not 0 <= goal_tick < self.catalog[goal_key]["frames"]:
            raise ValueError("Invalid goal frame")
        goal = _decode(*self._bank(goal_key), [goal_tick], self.cfg.channels)
        return Inputs(torch.as_tensor(frames[None], device=device).float() / 255,
                      encode_actions(torch.as_tensor(past[None], device=device)),
                      torch.as_tensor(goal, device=device).float() / 255)


def make_batch(frames, native, device) -> Batch:
    """Convert a main-line or 5-step branch batch. Keep labels separate from Inputs."""
    if frames.ndim != 5 or frames.shape[1] not in (9, 14) or native.shape != (*frames.shape[:2], 4, 4):
        raise ValueError("Expected aligned 4+5 or 4+10 windows")
    f = torch.as_tensor(frames).to(device, non_blocking=True).float() / 255
    a = encode_actions(torch.as_tensor(native).to(device, non_blocking=True))
    inputs = Inputs(f[:, :4].clone(), a[:, :4].clone(), f[:, -1].clone())
    return Batch(inputs, f[:, 4:], a[:, 4:])


class BranchData:
    """Four independent origins with eight alternatives each at the default batch size."""
    def __init__(self, uv: UVData):
        self.folder = uv.root / "data/e1_fixed10_random_branches_s1701"
        path = self.folder / "manifest_4320_starts.json"
        self.identity = digest(path)
        rows = json.loads(path.read_text())["records"]
        train = {r["id"]: r for r in uv.train}
        self.origins = []
        self.channels = uv.cfg.channels
        for row in rows:
            parent = train.get(row["segment"])
            if (not parent or row["split"] != "train" or row["branches"] != 8
                    or any(parent[k] != row[k] for k in ("session", "demo_sha256", "level"))
                    or any(k not in train for donor in row["donors"] for k, _ in donor)):
                raise ValueError("Branch outside the training split")
            self.origins.append(self.folder / row["directory"])

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, idx):
        path = self.origins[idx]
        history = np.load(path / "history.npy")[:, :self.channels]
        future = np.load(path / "future.npy", mmap_mode="r")[:, :5, :self.channels]
        actions = np.load(path / "actions.npy")[:, :9]
        if len(future) != 8 or not (actions[:, :4] == actions[:1, :4]).all():
            raise ValueError("Branch histories differ")
        frames = np.concatenate((np.broadcast_to(history, (8, *history.shape)), future), 1)
        return frames, actions

    def sample(self, seed, step, count, device):
        indices = np.random.default_rng([seed, step, 718]).choice(len(self), count, replace=False)
        f, a = zip(*(self[i] for i in indices))
        return make_batch(np.concatenate(f), np.concatenate(a), device)
