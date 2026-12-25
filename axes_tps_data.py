import json
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from axes_tps_render import BANK, B
from commands import commands, held_commands, records
from render_dsda_human_multimap import digest


class RGB:
    def __init__(self, row):
        p = BANK / row["demo_sha256"] / row["id"]
        self.index = np.load(str(p) + ".npy")
        self.raw = np.memmap(str(p) + ".rgb", dtype=np.uint8, mode="r")
        assert len(self.index) == row["frames"] + 1 and self.index[-1] == self.raw.size

    def get(self, ticks):
        a = np.zeros((len(ticks), 3, 192, 192), np.uint8)
        for j, t in enumerate(ticks):
            lo, hi = self.index[t : t + 2]
            img = cv2.imdecode(self.raw[lo:hi], 1)
            a[j, :, 24:168] = cv2.resize(
                img[:, :, ::-1], (192, 144), interpolation=cv2.INTER_AREA
            ).transpose(2, 0, 1)
        return a


@lru_cache(maxsize=48)
def rgb(key):
    return RGB(records()[key])


class Data:
    def __init__(self, step):
        self.rows = list(map(json.loads, Path("runs/axes_uv/train.jsonl").read_text().splitlines()))
        self.plan = np.load(B / "schedule.npy", mmap_mode="r")[32 * step :]

    def __len__(self):
        return len(self.plan)

    @lru_cache(maxsize=48)
    def source(self, i):
        r = self.rows[i]
        return RGB(r), commands(r)[0]

    def __getitem__(self, j):
        i, t = self.plan[j]
        a, u = self.source(i)
        ticks = t + np.arange(-3, 21) * 4
        return a.get(ticks), u[ticks[:, None] + np.arange(-3, 1)].astype(np.int32)


def batches(start, h):
    assert h == 20
    loader = torch.utils.data.DataLoader(
        Data(start),
        batch_size=32,
        num_workers=int(os.environ.get("LOADER_WORKERS", "8")),
        pin_memory=True,
        generator=torch.Generator().manual_seed(17),
    )
    for f, a in loader:
        yield f.cuda(non_blocking=True), a.cuda(non_blocking=True)


def dev(h):
    assert h == 20
    return np.load(B / "dev.npy", mmap_mode="r"), torch.from_numpy(np.load(B / "labels.npy")).cuda()


def dev_labels():
    selected = json.loads(Path("inputs/dev.json").read_text())
    assert len(selected) == 512
    labels = []
    for key, t in selected:
        assert records()[key]["split"] == "dev"
        ticks = t + np.arange(-3, 21) * 4
        a, v = held_commands(key)
        assert v[t - 15 : t + 81].all()
        labels.append(a[ticks[:, None] + np.arange(-3, 1)])
    np.save(B / "labels.npy", np.array(labels, np.int32))
    assert digest(B / "labels.npy") == "2fc28f2190f5cecc460e4825ea4464609cc46f53523591530fca42354e0f2c56"
    return selected


def prepare_views():
    selected = dev_labels()
    frames = np.lib.format.open_memmap(
        B / "dev.tmp.npy", mode="w+", dtype=np.uint8, shape=(512, 24, 3, 192, 192)
    )
    for j, (key, t) in enumerate(selected):
        frames[j] = rgb(key).get(t + np.arange(-3, 21) * 4)
    frames.flush()
    del frames
    (B / "dev.tmp.npy").replace(B / "dev.npy")
    print("Verified 512 validation windows", flush=True)


def history(r):
    return rgb(r["segment"]).get(r["start"] + np.arange(-3, 1) * 4)
