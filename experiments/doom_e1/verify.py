"""Recompute selections directly from the archived scores, or replay in DSDA."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

R = Path("reference")
INDEX = json.loads((R/"index.json").read_text())
SITES = json.loads((R/"suite.json").read_text())["sites"]
STATES = json.loads((R/"states.json").read_text())
K = 4096


def require(check, message):
    if not check:
        raise ValueError(message)


def select(tag, scores):
    """0-based average ranks for ties. Stable shortlist, first minimum within it."""
    if "costs" in scores:
        return int(np.argmin(scores["costs"]))
    branch = tag.startswith("branch")
    rank = np.zeros(len(scores["time"]))
    for key in (("time","mean","t_mid") if branch else ("time","t_mid")):
        x = scores[key]
        ordered = np.sort(x)
        rank += (ordered.searchsorted(x) + ordered.searchsorted(x, side="right") - 1) * .5
    top = np.argsort(rank, kind="stable")[:32 if branch else 4]
    return int(top[np.argmin(scores["t_mid"][top])])


def archive(tag):
    with np.load(R/f"{tag}.npz", allow_pickle=False) as f:
        return dict(f)


def pool(channels=3):
    from experiments.doom_baselines.data import UVData
    from experiments.doom_baselines.common import Config
    from experiments.doom_baselines.sites import sites
    uv = UVData(Path.cwd(), Config(channels=channels))
    items = sites(uv,"debug90")
    require([s.name for s in items] == [s.split("_",1)[1] for s in SITES], "Site order changed")
    return uv, items


def play(runtime, site, wires):
    with TemporaryDirectory() as folder:
        fork = runtime.engine.ReplayFork(runtime.ctx, Path(folder), site.demo, site.movie)
        cut = (site.tick+site.movie["outgoing_command_offset"])*4
        prefix = fork.original[:cut]
        teacher = fork.original[cut:cut+160]
        before, target = runtime.execute(fork,prefix,teacher,fork.original[cut+160:cut+168])
        ref = STATES[site.name]
        require(before == ref["start"] and target == ref["target"], f"Teacher mismatch {site.name}")
        unique = list(dict.fromkeys([teacher.hex(), *wires]))
        start, states = runtime.batch(fork,prefix,unique)
        require(start == before and states[0] == target, f"Batch mismatch {site.name}")
    outcomes = {w:runtime.endpoint(s,target)["reached"] for w,s in zip(unique,states,strict=True)}
    return np.array([outcomes[w] for w in wires], dtype=bool)


def verify(tag, runtime=None, items=None, mode=None, workers=3, limit=90):
    table = R / INDEX[tag]["table"]
    with table.open() as f:
        rows = list(csv.DictReader(f))
    require([r["site"] for r in rows] == SITES, tag+" site order")
    data = archive(tag)
    wires, hits = data.pop("wires"), data.pop("hits")
    require(wires.shape == (90,K,160) and wires.dtype == np.uint8, tag+" wires")
    require(hits.shape == (90,K) and hits.dtype == bool, tag+" labels")
    for key, scores in data.items():
        require(scores.shape == (90,K) and np.isfinite(scores).all(), tag+" "+key)
    picked = []
    for i, row in enumerate(rows):
        j = select(tag, {k:v[i] for k,v in data.items()})
        require((j, int(hits[i,j]), int(hits[i].sum()), wires[i,j].tobytes().hex()) ==
                (int(row["index"]),int(row["hit"]),int(row["hits4096"]),row["wire_hex"]),
                f"{tag} selection mismatch at {row['site']}")
        picked.append(j)
    values = [int(hits[np.arange(90),picked].sum()),int(hits.any(1).sum()),int(hits.sum())]
    meta = json.loads(table.with_name("summary.json").read_text())
    keys = ("selected_count","oracle_count","hits") if "costs" in data else ("selected_hits","oracle_hits","candidate_hits")
    require(values == [meta[k] for k in keys], tag+" summary")
    print(f"{tag:9} {values[0]:2}/90  {values[1]:2}/90  {values[2]:6}/{hits.size}", flush=True)
    if runtime:
        def run(i):
            idx = slice(None) if mode=="all" else [picked[i]]
            got = play(runtime,items[i],[w.tobytes().hex() for w in wires[i,idx]])
            np.testing.assert_array_equal(got,hits[i,idx],err_msg=f"{tag} {SITES[i]}")
        with ThreadPoolExecutor(workers) as executor:
            list(executor.map(run,range(limit)))
        print("DSDA verified",tag,limit,mode,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", choices=("selected","all"))
    parser.add_argument("--models", nargs="+", choices=list(INDEX), default=list(INDEX))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--sites", type=int, default=90, choices=range(1,91), metavar="1..90")
    args = parser.parse_args()
    runtime = items = None
    if args.replay:
        from experiments.doom_baselines.replay_baseline import _runtime
        _, items = pool()
        runtime = _runtime(Path.cwd())
    require(len(set(SITES))==90 and all(name.startswith("test_" if i<54 else "extra_")
            for i,name in enumerate(SITES)), "Invalid split")
    print("model     chosen oracle candidate hits")
    for tag in args.models:
        verify(tag,runtime,items,args.replay,args.workers,args.sites)
