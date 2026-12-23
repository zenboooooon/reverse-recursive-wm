"""Replay the 90 × 4096 preselected E1 plans under the BASELINE.md protocol.

The gameplay-trace evaluator remains separate. This command uses exactly the
endpoint, reference probe and batched DSDA engine used by axes_selection_eval.
Rerunning with the same input resumes at the boundary between complete sites.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import chdir
import csv
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from .common import Config
from .data import UVData, digest
from .propose import write_json
from .replay import summarize
from .sites import engine_helpers, sites


K = 4096
N_SITES = 90


def _runtime(root):
    engine = engine_helpers(root)
    # reverse_batch resolves its executable relative to the import-time cwd.
    # Resolve it once before worker threads and restore the caller's cwd.
    with chdir(root):
        sys.path.insert(0, str(root))
        try:
            import reverse_batch
            from e1_fixed10_eval import endpoint
            from uvmax_idm4_endpoint import execute, TARGET
        finally:
            sys.path.pop(0)
        probe = (TARGET / "dsda-probe").resolve(strict=True)
        if reverse_batch.ENGINE != probe.with_name("dsda-batch") or not probe.is_relative_to(root):
            raise ValueError("The DSDA engine belongs to a different Doom checkout")
        ctx = engine.renderer_context(engine.ROOT, dsda=probe)
    return SimpleNamespace(engine=engine, ctx=ctx, execute=execute, batch=reverse_batch.execute_batch,
                           endpoint=endpoint, probe=probe, executable=reverse_batch.ENGINE)


def _check_sites(info, done, pool):
    names = [s.name for s in pool]
    if (info["split"] != "debug90" or info["seed"] != 17 or info["swap"]
            or info["candidates"] != K or info["spec"]["config"]["horizon"] != 10
            or len(names) != N_SITES or len(set(names)) != N_SITES
            or info["sites"] != names or set(done["plans"]) != set(names)):
        raise ValueError("Expected the fixed 54 test + 36 extra sites, seed 17, 4096 ten-action plans")


def _read_plan(path, site, checksum):
    if digest(path) != checksum:
        raise ValueError(f"Changed saved proposals at {site.name}")
    plan = json.loads(path.read_text())
    pick, wires = plan["selected"], plan["wires"]
    costs = np.asarray(plan["costs"])
    if (plan["site"] != site.name or plan["goal"] != site.name
            or plan["seed"] != int(site.session[:8], 16) + site.tick + 17
            or type(pick) is not int or not 0 <= pick < K or len(wires) != K
            or costs.shape != (K,) or not np.isfinite(costs).all()
            or plan["unique"] != len(set(wires)) or not np.isfinite(plan["ms"])):
        raise ValueError(f"Invalid preselected trajectory at {site.name}")
    if any(len(wire) != 320 or wire.lower() != wire for wire in wires):
        raise ValueError("Expected the canonical v109 hex encoding")
    raw = np.frombuffer(bytes.fromhex("".join(wires)), dtype=np.uint8).reshape(K, 40, 4)
    if np.any(raw[:, :, :2] == 128) or np.any(raw[:, :, 3] > 63):
        raise ValueError("Illegal Doom command")
    return plan


def _play(uv, runtime, site, plan):
    wires, pick = plan["wires"], plan["selected"]
    unique = list(dict.fromkeys(wires))
    with TemporaryDirectory() as folder:
        fork = runtime.engine.ReplayFork(runtime.ctx, Path(folder), site.demo, site.movie)
        cut = (site.tick + site.movie["outgoing_command_offset"]) * 4
        prefix = fork.original[:cut]
        moves = uv.commands(site.segment, site.tick + 4 * np.arange(1, 11)).reshape(40, 4)
        teacher = runtime.engine.native_to_wire(moves[:, :3], moves[:, 3])
        if teacher != fork.original[cut:cut + 160]:
            raise ValueError(f"Recorded commands do not match the demo at {site.name}")
        before, target = runtime.execute(fork, prefix, teacher, fork.original[cut + 160:cut + 168])
        shared, states = runtime.batch(fork, prefix, unique)
        if (shared != before or len(states) != len(unique) or shared["consumed"] != cut // 4
                or target["consumed"] != cut // 4 + 40
                or any(s["consumed"] != target["consumed"] for s in states)):
            raise RuntimeError(f"DSDA prefix or 40-tic alignment failed at {site.name}")

    # Only now calculate success. All scoring, including tie breaking, is fixed
    # by the saved plan. Duplicate commands keep their full multiplicity.
    indices = {wire: j for j, wire in enumerate(unique)}
    order = np.array([indices[w] for w in wires])
    outcomes = [runtime.endpoint(state, target) for state in states]
    hits = np.array([out["reached"] for out in outcomes], dtype=bool)[order]
    chosen = outcomes[order[pick]]
    stats = dict(selected=int(hits[pick]), unique=len(unique), duplicate_rate=1 - len(unique) / len(wires),
                 position_error=chosen["distance"], orientation_error=chosen["heading"],
                 already_reached=int(runtime.endpoint(before, target)["reached"]),
                 oracle=int(hits.any()), candidate_success=float(hits.mean()),
                 selection_gap=int(hits.any()) - int(hits[pick]))
    row = dict(site=site.name, goal=plan["goal"], session=site.session, level=site.level, tick=site.tick,
               seed=plan["seed"], selected=pick, hits=int(hits.sum()), stats=stats, ms=plan["ms"],
               start=before, target=target, selected_state=states[order[pick]], wire_hex=wires[pick])
    arrays = dict(wires=np.asarray(wires, dtype="S320"), hits=hits, costs=np.asarray(plan["costs"]),
                  selected=pick, distance=np.array([o["distance"] for o in outcomes])[order],
                  heading=np.array([o["heading"] for o in outcomes])[order])
    return row, arrays


def _case(uv, runtime, site, plans, out, checksum):
    path = out / (site.name + ".json")
    archive = path.with_suffix(".npz")
    plan = _read_plan(plans / path.name, site, checksum)
    if path.exists():
        row = json.loads(path.read_text())
        if (row["plan_sha256"] != checksum or row["site"] != site.name
                or row["selected"] != plan["selected"] or row["archive_sha256"] != digest(archive)):
            raise ValueError(f"Corrupt or incompatible saved replay at {site.name}")
        return row
    row, arrays = _play(uv, runtime, site, plan)
    # The site's JSON is the commit record. A partial NPZ is disposable.
    scratch = archive.with_suffix(".npz.tmp")
    with scratch.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    scratch.replace(archive)
    row.update(plan_sha256=checksum, archive_sha256=digest(archive))
    write_json(path, row)
    return row


def _summary(rows, info):
    result = summarize(rows)
    levels = sorted({r["level"] for r in rows})
    maps = {m: summarize([r for r in rows if r["level"] == m]) for m in levels}
    times = np.array([r["ms"] for r in rows])
    result.update(maps=maps, excluded=0, map_mean_selected=float(np.mean([v["selected"] for v in maps.values()])),
                  selected_count=sum(r["stats"]["selected"] for r in rows),
                  oracle_count=sum(r["stats"]["oracle"] for r in rows),
                  hits=sum(r["hits"] for r in rows), total_candidates=len(rows) * K,
                  unique_replays=sum(r["stats"]["unique"] for r in rows),
                  median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)))
    if info.get("budget_ms") is not None:
        result["over_budget"] = float(np.mean(times > info["budget_ms"]))
    return result


def _write_csv(out, rows):
    path = out / "selected90.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["site", "index", "hit", "hits4096", "unique", "distance", "heading", "ms", "wire_hex"])
        for i, row in enumerate(rows):
            stats = row["stats"]
            prefix = "test_" if i < 54 else "extra_"
            writer.writerow([prefix + row["site"], row["selected"], stats["selected"], row["hits"],
                             stats["unique"], stats["position_error"], stats["orientation_error"],
                             row["ms"], row["wire_hex"]])
    tmp.replace(path)


def _run(args):
    plans = args.plans.resolve()
    out = args.out.resolve()
    done = json.loads((plans / "complete.json").read_text())
    if done["identity"] != digest(plans / "identity.json"):
        raise ValueError("Plan identity changed")
    info = json.loads((plans / "identity.json").read_text())
    uv = UVData(args.doom_root, Config(**info["spec"]["config"]))
    if uv.identity != info["spec"]["data"]:
        raise ValueError("Changed UV data manifest")
    pool = sites(uv, "debug90")
    _check_sites(info, done, pool)
    runtime = _runtime(uv.root)
    identity = dict(protocol="doom-baseline-v1", plans=digest(plans / "complete.json"),
                    probe=digest(runtime.probe), engine=digest(runtime.executable), selected_only=False)
    manifest = out / "identity.json"
    if manifest.exists():
        if identity != json.loads(manifest.read_text()):
            raise ValueError("Output folder belongs to another experiment")
    elif any(p.name not in {".lock", "identity.tmp"} for p in out.iterdir()):
        raise ValueError("Refusing to reuse an unidentified result folder")
    else:
        write_json(manifest, identity)

    results = {}

    def status(state, **extra):
        stamp = datetime.now(timezone.utc).isoformat()
        progress = dict(state=state, completed=len(results), total=len(pool), timestamp=stamp, **extra)
        write_json(out / "status.json", progress)
        print(json.dumps(progress), flush=True)

    status("running")
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            jobs = [workers.submit(_case, uv, runtime, s, plans, out, done["plans"][s.name]) for s in pool]
            try:
                for job in as_completed(jobs):
                    row = job.result()
                    results[row["site"]] = row
                    status("running", site=row["site"])
            except BaseException:
                for job in jobs:
                    job.cancel()
                raise
        rows = [results[s.name] for s in pool]
        _write_csv(out, rows)
        write_json(out / "excluded.json", {})
        write_json(out / "system.json", info)
        summary = _summary(rows, info)
        status("complete")
        write_json(out / "summary.json", summary)
        return summary
    except BaseException as error:
        status("failed", error=repr(error))
        raise


def run(args):
    if args.workers < 1 or args.plans.resolve() == args.out.resolve():
        raise ValueError("Use at least one worker and a separate output folder")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doom-root", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    print(json.dumps(run(parser.parse_args())))

