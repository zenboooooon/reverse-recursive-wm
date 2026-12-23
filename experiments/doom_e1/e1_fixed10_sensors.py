"""Read synchronized renderer outputs on the same tic grid as the native command bank."""
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

CACHE = Path(__file__).resolve().parent / "data/uvmax_lower_96"
from uvmax_sensors import Frames, SIZE, HEIGHT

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
    row = recordings()[key]
    a, valid = native(row)
    return a, valid


def native(row):
    begin = row['incoming_command_offset']
    cut = slice(begin, begin+row['frames']+1)
    with np.load(row['native_path']) as f:
        return np.column_stack([f[k][cut] for k in ('forward','side','angleturn','button_flags')]).astype(np.int16), f['valid'][cut]


def read_frames(key, ticks):
    return decode_window(bank(key), ticks)

def decode_window(frames, ticks):
    out = np.zeros((len(ticks), 5, 192, 192), np.uint8)
    top = (SIZE - HEIGHT) // 2
    for j, tick in enumerate(ticks):
        crop = frames[tick][:, top:top + HEIGHT].transpose(1, 2, 0)
        out[j, :3, 24:168] = cv2.resize(crop[:, :, :3], (192, 144), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)
        out[j, 3:, 24:168] = cv2.resize(crop[:, :, 3:], (192, 144), interpolation=cv2.INTER_NEAREST_EXACT).transpose(2, 0, 1)
    return out


def sample_window(key, t):
    ticks = t + np.arange(-3, 11) * 4
    ix = ticks[:, None] + np.arange(-3, 1)
    native, valid = commands(key)
    if not valid[ix].all():
        return None
    return read_frames(key, ticks), native[ix].astype(np.int32)
