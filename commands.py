import gzip
import json
from functools import lru_cache
from pathlib import Path

import numpy as np


def index(name):
    with gzip.open(Path("inputs") / (name + ".jsonl.gz"), "rt", encoding="utf8") as stream:
        return list(map(json.loads, stream))


def commands(r, *, extra=0):
    begin = r["incoming_command_offset"]
    s = slice(begin, begin + r["frames"] + extra)
    with np.load(r["native_path"]) as f:
        a = np.column_stack([f[k][s] for k in ("forward", "side", "angleturn", "button_flags")]).astype(
            np.int16
        )
        v = f["valid"][s]
    assert len(a) >= r["frames"], r["id"]
    return a, v


def valid(v, h):
    n = np.r_[0, np.cumsum(~v)]
    length = (4 + h) * 4
    return np.flatnonzero(n[length:] == n[:-length]) + 15


@lru_cache(maxsize=1)
def records():
    return {r["id"]: r for r in index("segments")}


@lru_cache(maxsize=128)
def held_commands(key):
    return commands(records()[key])
