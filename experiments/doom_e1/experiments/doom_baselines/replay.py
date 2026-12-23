"""Execute persisted choices with the local DSDA gameplay-trace probe, never the planner."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .common import Config, encode_actions, pack_wire
from .data import UVData, digest
from .propose import write_json
from .sites import engine_helpers, sites


class InvalidReference(Exception):
    """An unusable recorded start, independent of the proposed candidates."""


def _state(row):
    pose = {k: float(row[k]) for k in ("x", "y", "z", "yaw_deg")}
    return dict(**pose, **{k: int(row[k]) for k in ("episode", "map", "hp", "dead", "consumed")})


def trace(fork, prefix, wire, tail=bytes(8)):
    path = fork.folder / "trace.csv"
    path.unlink(missing_ok=True)
    commands = prefix + wire + tail
    (fork.folder / "fork.lmp").write_bytes(fork.header + commands + b"\x80")
    args = fork.args[:fork.args.index("-export_ghost")] + ["-nomusic", "-nosfx", "-config", "fork.cfg", "-nodraw"]
    p = subprocess.run(args, cwd=fork.folder, env=dict(fork.env, UV_GAMEPLAY_TRACE=str(path)),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    if p.returncode or not path.exists() or f"Timed {len(commands)//4} gametics".encode() not in p.stdout:
        raise RuntimeError(f"DSDA gameplay probe failed: {p.stdout[-500:]!r}")
    start = len(prefix) // 4
    with path.open() as stream:
        rows = [r for r in csv.DictReader(stream) if start <= int(r["consumed"]) <= start + 41]
    ticks = [_state(r) for r in rows if r["event"] == "tic" and int(r["consumed"]) <= start + 40]
    if not ticks or ticks[0]["consumed"] != start:
        raise RuntimeError("Failed to restore start")
    if any(r["event"] == "level_complete" for r in rows):
        return ticks[0], None, "exit"
    if [s["consumed"] for s in ticks] != list(range(start, start + 41)):
        return ticks[0], None, "short"
    reason = "dead" if any(s["dead"] or s["hp"] <= 0 for s in ticks) else None
    return ticks[0], ticks[-1], reason


def endpoint(state, target, failure=None):
    if state is None:
        return dict(reached=False, distance=None, heading=None, reason=failure, state=None)
    distance = math.dist([state[k] for k in "xyz"], [target[k] for k in "xyz"])
    heading = abs((state["yaw_deg"] - target["yaw_deg"] + 180) % 360 - 180)
    same = all(state[k] == target[k] for k in ("episode", "map"))
    ok = same and not failure and distance <= 36 and heading <= 15
    return dict(reached=ok, distance=distance, heading=heading, reason=failure, state=state)


def evaluate_site(uv, engine, ctx, site, record, selected_only):
    wires = [bytes.fromhex(w) for w in record["wires"]]
    k = len(wires)
    pick = record["selected"]
    if (not k or not 0 <= pick < k or any(len(w) != 160 for w in wires)
            or any(128 in w[::4] or max(w[3::4]) > 63 for w in wires)):
        raise ValueError("Invalid saved v109 plan")
    with TemporaryDirectory() as tmp:
        fork = engine.ReplayFork(ctx, Path(tmp), site.demo, site.movie)
        cut = (site.tick + site.movie["outgoing_command_offset"]) * 4
        prefix = fork.original[:cut]
        human = uv.commands(site.segment, site.tick + 4 * np.arange(1, 11)).reshape(40, 4)
        teacher = engine.native_to_wire(human[:, :3], human[:, 3])
        if teacher != fork.original[cut:cut + 160]:
            raise InvalidReference("Incoming commands do not match the demo")
        before, goal, reason = trace(fork, prefix, teacher, fork.original[cut + 160:cut + 168])
        if reason or f"E{goal['episode']}M{goal['map']}" != site.level:
            raise InvalidReference(reason or "Unexpected map")
        if trace(fork, prefix, teacher) != (before, goal, None):
            raise InvalidReference("Teacher replay diverged with a neutral suffix")
        # Controls use no held-out action statistics.
        sample = np.random.default_rng(record["seed"]).integers(len(uv))
        i, t = uv.plan[sample]
        random = uv.commands(uv.train[i]["id"], t + 4 * np.arange(1, 11))
        random_wire = pack_wire(encode_actions(torch.as_tensor(random[None])))[0]
        tested = [wires[pick]] if selected_only else wires
        outcomes = {}
        for wire in dict.fromkeys([*tested, bytes(160), random_wire]):
            start, end, reason = trace(fork, prefix, wire)
            if start != before:
                raise RuntimeError("Candidate did not start at the reference state")
            outcomes[wire] = endpoint(end, goal, reason)
    chosen = outcomes[wires[pick]]
    stats = dict(selected=int(chosen["reached"]), unique=len(set(wires)),
                 duplicate_rate=1 - len(set(wires)) / k, position_error=chosen["distance"],
                 orientation_error=chosen["heading"], already_reached=int(endpoint(before, goal)["reached"]),
                 idle=int(outcomes[bytes(160)]["reached"]), random=int(outcomes[random_wire]["reached"]))
    if not selected_only:
        hits = [outcomes[w]["reached"] for w in wires]
        stats.update(oracle=int(any(hits)), candidate_success=sum(hits) / k,
                     selection_gap=int(any(hits)) - stats["selected"])
    return dict(site=site.name, level=site.level, session=site.session, start=before, target=goal,
                stats=stats, selected=pick, random_wire=random_wire.hex(),
                outcomes={w.hex(): out for w, out in outcomes.items()})


def summarize(rows):
    if not rows:
        raise ValueError("No valid reference sites")
    result = dict(count=len(rows))
    for key in rows[0]["stats"]:
        values = [row["stats"][key] for row in rows if row["stats"][key] is not None]
        result[key] = sum(values) / len(values) if values else None
    result["endpoints"] = sum(row["stats"]["position_error"] is not None for row in rows)
    outside = [r["stats"]["selected"] for r in rows if not r["stats"]["already_reached"]]
    result.update(outside_count=len(outside), outside_selected=sum(outside) / len(outside) if outside else None)
    return result


def run(args):
    def read(path):
        return json.loads((args.plans / path).read_text())
    done = read("complete.json")
    if done["identity"] != digest(args.plans / "identity.json"):
        raise ValueError("Plan identity has changed")
    info = read("identity.json")
    uv = UVData(args.doom_root, Config(**info["spec"]["config"]))
    if uv.identity != info["spec"]["data"]:
        raise ValueError("Changed UV data manifest")
    engine = engine_helpers(uv.root)
    ctx = engine.renderer_context(engine.ROOT, dsda=args.probe.resolve(strict=True))
    pool = {s.name: s for s in sites(uv, info["split"])}
    args.out.mkdir(parents=True, exist_ok=False)
    identity = dict(plans=digest(args.plans / "complete.json"), probe=digest(args.probe),
                    selected_only=args.selected_only)
    write_json(args.out / "identity.json", identity)
    rows, excluded = [], {}
    for name in info["sites"]:
        site = pool[name]
        path = name + ".json"
        if digest(args.plans / path) != done["plans"][name]:
            raise ValueError("Plan changed after selection")
        record = read(path)
        if record["site"] != name or len(record["wires"]) != info["candidates"]:
            raise ValueError("Plan does not match original site or budget")
        try:
            row = evaluate_site(uv, engine, ctx, site, record, args.selected_only)
        except InvalidReference as exc:
            excluded[name] = str(exc)
            continue
        row["ms"] = record["ms"]
        row["goal"] = record["goal"]
        rows.append(row)
        write_json(args.out / path, row)
    write_json(args.out / "excluded.json", excluded)
    maps = {level: summarize([r for r in rows if r["level"] == level])
            for level in sorted({r["level"] for r in rows})}
    summary = summarize(rows)
    summary.update(map_mean_selected=sum(r["selected"] for r in maps.values()) / len(maps),
                   excluded=len(excluded), maps=maps)
    times = [r["ms"] for r in rows]
    summary.update(median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)))
    if info.get("budget_ms") is not None:
        summary["over_budget"] = float(np.mean(np.asarray(times) > info["budget_ms"]))
    write_json(args.out / "system.json", info)
    write_json(args.out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("doom-root", "probe", "plans", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--selected-only", action="store_true")
    print(json.dumps(run(parser.parse_args())))


if __name__ == "__main__":
    main()
