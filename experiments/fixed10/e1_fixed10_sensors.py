"""Read synchronized renderer outputs on the same tic grid as the native command bank."""
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from uvmax_lower_data import CACHE, read_native
import zlib

SIZE = 196
HEIGHT = 147


class Frames:
    def __init__(self, path):
        self.index = np.load(path.with_suffix(".npy"))
        self.data = np.memmap(path, dtype=np.uint8, mode="r")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        a,b,c = self.index[i]
        rgb = cv2.imdecode(self.data[a:b], cv2.IMREAD_COLOR)[:,:,::-1]
        aux = np.frombuffer(zlib.decompress(self.data[b:c]), np.uint8)
        pixels = SIZE*HEIGHT
        frame = np.zeros((5,SIZE,SIZE), dtype=np.uint8)
        crop = frame[:, (SIZE-HEIGHT)//2:(SIZE-HEIGHT)//2+HEIGHT]
        crop[:3] = rgb.transpose(2,0,1)
        crop[3] = aux[:pixels].reshape(HEIGHT,SIZE)
        crop[4] = np.unpackbits(aux[pixels:],count=pixels).reshape(HEIGHT,SIZE)*255
        return frame

ROOT = CACHE.parent / "uvmax_e1_rgbdm196"
MANIFEST = ROOT / "episodes.jsonl"


@lru_cache(maxsize=1)
def recordings():
    return {r["id"]: r for r in map(json.loads, MANIFEST.read_text().splitlines())}


@lru_cache(maxsize=48)
def bank(key):
    row = recordings()[key]
    cv2.setNumThreads(1)
    return Frames(ROOT / row["demo_sha256"] / (key + ".pack"))


def verify(rows):
    catalog = recordings()
    assert set(catalog) == {row["id"] for row in rows}
    for row in rows:
        key = row["id"]
        source = catalog[key]
        for field in ("session", "split", "demo_sha256", "level", "frames", "category", "source"):
            if source[field] != row[field]:
                raise ValueError(f"Sensor manifest mismatch: {key}, {field}")
        frames = bank(key)
        index = frames.index
        if (index.shape != (row["frames"], 3) or index[0, 0] != 0
                or index[-1, -1] != frames.data.size
                or not (np.diff(index, axis=1) > 0).all()
                or not np.array_equal(index[1:, 0], index[:-1, -1])):
            raise ValueError(f"Incomplete sensor bank: {key}")
    bank.cache_clear()


@lru_cache(maxsize=128)
def commands(key):
    with np.load(CACHE / "segments" / key / "timing.npz") as timing:
        return read_native(CACHE / "segments" / key), timing["valid"]


def sample_window(key, t):
    ticks = t + np.arange(-3, 11) * 4
    ix = ticks[:, None] + np.arange(-3, 1)
    native, valid = commands(key)
    if not valid[ix].all():
        return None
    frames = bank(key)
    out = np.zeros((14, 5, 192, 192), np.uint8)
    top = (SIZE - HEIGHT) // 2
    for j, tick in enumerate(ticks):
        crop = frames[tick][:, top:top + HEIGHT].transpose(1, 2, 0)
        out[j, :3, 24:168] = cv2.resize(crop[:, :, :3], (192, 144), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)
        out[j, 3:, 24:168] = cv2.resize(crop[:, :, 3:], (192, 144), interpolation=cv2.INTER_NEAREST_EXACT).transpose(2, 0, 1)
    return out, native[ix].astype(np.int32)
