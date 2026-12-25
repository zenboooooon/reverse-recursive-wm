"""Checks the reconstructed commands and runs a small CPU inference without updating weights."""

import hashlib
import io
import json
from collections import defaultdict

import cv2
import numpy as np
import torch

import axes_tps_forks as forks
import axes_tps_render as render
from axes_block4 import BlockWM
from axes_dino_swaps import ScreenSwaps
from axes_tps_data import Data, dev_labels, prepare_views, rgb
from axes_tps_render import BANK, B, write
from commands import commands, index, records


def groups():
    result = defaultdict(list)
    for r in records().values():
        result[r["demo_sha256"]].append(r)
    return result


def check_commands():
    dev_labels()
    rows = ScreenSwaps().rows
    for r in rows:
        buf = io.BytesIO()
        np.save(buf, forks.branch_actions(r))
        assert hashlib.sha256(buf.getvalue()).hexdigest() == r["actions_sha256"], r["directory"]
    print("Verified validation labels and 27,648 branch action sequences", flush=True)


def smoke():
    """One UV Max prefix, one other category and one legacy demo. Full data not required."""
    import os
    from pathlib import Path

    from prepare import assets, fetch, layout

    assets()
    layout()
    BANK.mkdir(exist_ok=True)
    forks.BR.mkdir(exist_ok=True)
    render.context()
    forks.ctx = render.ctx
    forks.demos = {r["demo_sha256"]: r for r in index("commands")}
    forks.movies = {r["demo_sha256"]: r for r in index("fork_maps")}
    s = ScreenSwaps().rows[0]
    g = groups()
    keys = [
        s["demo_sha256"],
        next(k for k, a in g.items() if a[0]["category"] != "UV Max" and len(a) == 1),
        next(k for k, a in g.items() if a[0].get("legacy")),
    ]
    cache = Path(os.environ["DSDA_CACHE"]) if os.getenv("DSDA_CACHE") else None
    required = set(keys) | {records()[key]["demo_sha256"] for path in s["donors"] for key, _ in path}
    for k in sorted(required):
        fetch(forks.demos[k], cache)
    # Only this start's action donors are needed for the smoke test.
    subset = {
        key: commands(r, extra=1)
        for key, r in records().items()
        if r["demo_sha256"] in required and r["split"] == "train"
    }
    for k in keys:
        print("TPS frames", render.render((forks.demos[k], g[k])), flush=True)
    forks.start(s, subset)
    forks.verify(s)
    ticks = s["start"] + np.arange(-4, 21) * 4
    f = rgb(s["segment"]).get(ticks)
    a = subset[s["segment"]][0][ticks[:, None] + np.arange(-3, 1)].astype(np.int32)
    forward(np.stack([f[:-1], f[1:]]), np.stack([a[:-1], a[1:]]), s)


@torch.no_grad()
def forward(f, a, branch):
    model = BlockWM(64, device="cpu").eval()
    signature = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        signature.update(name.encode())
        signature.update(tensor.detach().cpu().numpy().tobytes())
    assert signature.hexdigest() == "20b6274ed4210a95e325a1ec342d59d74e7cf4c82df035a740744bbd41010a68", (
        "A256 initial state differs"
    )
    print("Verified A256 initialization (seed 17)")
    f = torch.from_numpy(f)
    a = torch.from_numpy(a)
    z, g = model.encode(f, a)
    assert z.shape == g.shape == (2, 21, 640)
    loss, metrics = model.objective(z, a)
    aux, _ = model.encoder.latent_objective(z[:, :11], g[:, :11], a[:, :14], overlap_weight=0.0)
    tg, dg = model.forward_real(z, a)
    gen = model.gen_local(z, torch.Generator().manual_seed(17))
    p = forks.BR / branch["directory"]
    x, y, u = [
        torch.from_numpy(np.load(p / (key + ".npy"))[None]) for key in ["history", "future", "actions"]
    ]
    local, _ = model.local_real(z, a, (x, y, u[:, :, :8]))
    path, cmd = model.sample(z[:, 0], z[:, -1], 20.0, torch.Generator().manual_seed(17))
    assert cmd.shape == (2, 20, 4, 4) and path.shape == (2, 6, 640)
    assert all(torch.isfinite(t) for t in [loss, aux, tg, dg, gen, local])
    print("CPU smoke OK, dense", tuple(z.shape), "path", tuple(path.shape), "actions", tuple(cmd.shape))


def full():
    from train import metadata

    assert json.loads((B / "max_done.json").read_text())["verified"] == 452
    assert json.loads((B / "extra_done.json").read_text())["verified"] == 1438
    assert json.loads((B / "forks_done.json").read_text())["starts"] == 3456
    rows = ScreenSwaps().rows
    for r in rows:
        forks.verify(r)
    prepare_views()
    data = Data(0)
    assert len(data) == 640000
    f, a = map(np.stack, zip(data[0], data[1]))
    forward(f, a, rows[0])
    write(B / "ready.json", metadata())


if __name__ == "__main__":
    import sys

    cv2.setNumThreads(1)
    {"smoke": smoke, "commands": check_commands, "full": full}[sys.argv[1]]()
