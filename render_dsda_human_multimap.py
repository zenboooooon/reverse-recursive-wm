"""Replay attributed single-player DSDA recordings and publish synchronized RGB segments.

Run from the project virtualenv (cv2 + numpy). The dataset-local DSDA runtime is
0.27.5. The bundled shareware WAD covers episode 1. Supply matching owned
IWADs with --doom-wad and --doom2-wad to render other individual levels.
"""

import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE / "data" / "dsda_human_multimap"
CFG = HERE / "dsda.cfg"
ASSETS = HERE / "data/e1m1_assets"
LEGACY = HERE / "data/dsda-doom-e1m1-uvmax"
STAT = re.compile(
    r"^(\w+) -\s+([\d:.]+)\s+\(\s*([\d:.]+)\)\s+K:\s*(\d+)/(\d+)\s+I:\s*\d+/\d+\s+S:\s*(\d+)/(\d+)"
)
PORT = ("SDL_VIDEODRIVER", "SDL_AUDIODRIVER", "SDL_RENDER_DRIVER")
BUILD = 2


def digest(path):
    with path.open("rb") as inp:
        return hashlib.file_digest(inp, "sha256").hexdigest()


def seconds(clock):
    value = 0.0
    for field in clock.split(":"):
        value = 60 * value + float(field)
    return value


def command_profile(row):
    if row["wad"] == "doom" and re.fullmatch(r"Episode [1-4]", row["level"]):
        return "episode"
    if re.fullmatch(r"E[1-4]M[1-9]s?|Map \d\ds?", row["level"], re.I):
        return "level"
    return None


def check_simulation(row, path):
    """Only accept a complete route and the archived timer; discard intermissions."""
    if not (path / "levelstat.txt").is_file():
        raise ValueError("replay did not exit a level")
    stats = [STAT.match(line.strip()) for line in (path / "levelstat.txt").read_text().splitlines()]
    if not stats or not all(stats):
        raise ValueError("unrecognized level statistics")
    run = command_profile(row)
    if run == "episode":
        ep = row["start_episode"]
        if stats[0][1] != f"E{ep}M1" or stats[-1][1] != f"E{ep}M8":
            raise ValueError("episode does not finish its registered route")
        # DSDA tables include either the full time or the total through map 7.
        eligible = [seconds(s[3]) for s in stats if s[1] in (f"E{ep}M7", f"E{ep}M8")]
        if row["seconds"] not in eligible:
            raise ValueError("episode clock disagrees with archive")
    else:
        expected = row["level"].replace(" ", "").upper()
        observed = stats[0][1].upper()
        # DSDA lists all-kill / secrets categories in a single E1M3 table.
        # Both nonstandard runs below explicitly name E1M3s in the author's
        # README. Require tic-precision timing to accept a grouped exit.
        grouped_e1m3 = (
            expected == "E1M3"
            and observed == "E1M3S"
            and "." in row["time"]
            and (
                row["category"] in {"UV Max", "UV Fast", "UV Respawn", "Tyson", "NM 100S", "NoMo 100S"}
                or row["id"] in {102656, 102657}
            )
        )
        if observed != expected and not grouped_e1m3:
            raise ValueError("level or exit type disagrees with archive")
        stats = stats[:1]  # An individual-level demo can continue playing after its registered exit.
        actual = seconds(stats[0][2])
        if (
            (round(actual * 35) != round(row["seconds"] * 35))
            if "." in row["time"]
            else int(actual) != int(row["seconds"])
        ):
            raise ValueError("level clock disagrees with archive")

    data = (path / "trace.gst").read_bytes()
    if data[:8] != bytes.fromhex("0200000001000000") or (len(data) - 8) % 36:
        raise ValueError("not a solo DSDA v2 ghost trace")
    trace = np.frombuffer(data[8:], dtype="<i4").reshape(-1, 9)
    if not len(trace):
        raise ValueError("empty gameplay trace")
    clocks, maps, episodes = trace[:, 8], trace[:, 6], trace[:, 7]
    breaks = np.flatnonzero((np.diff(clocks) != 1) | (np.diff(maps) != 0) | (np.diff(episodes) != 0)) + 1
    starts, stops = np.r_[0, breaks], np.r_[breaks, len(trace)]
    if run == "level":
        starts, stops = starts[:1], stops[:1]
    if len(starts) != len(stats) or int(clocks[0]) != 1:
        raise ValueError("ghost gameplay transitions disagree with map exits")
    analysis = dict(
        line.strip().split(" ", 1) for line in (path / "analysis.txt").read_text().splitlines()
    )
    if analysis.get("reborn") == "1":
        raise ValueError("respawn may add frame discontinuities")
    segments = []
    for j, (a, b, stat) in enumerate(zip(starts, stops, stats)):
        map_id = f"E{episodes[a]}M{maps[a]}" if row["wad"] == "doom" else f"MAP{maps[a]:02}"
        tics = round(35 * seconds(stat[2]))
        if stat[1].upper().removesuffix("S") != map_id or abs(b - a - tics) > 1:
            raise ValueError("per-map timer disagrees with in-level tic trace")
        # The ghost stream skips the very first tic of the recording, but includes
        # the first tic on subsequent maps. DSDA does not capture a screen on a
        # game-state transition with cap_wipescreen=0. For Doom episodes each
        # completed intermediate map has a single intermission.
        first = int(clocks[a]) + int(j > 0)
        last = min(int(clocks[b - 1]), row["num_tics"] - 2)
        if last < first:
            raise ValueError("no synchronized gameplay")
        segments.append(
            dict(
                segment_index=j,
                map=map_id,
                episode=f"dsda-{row['id']}-{j}",
                frames=last - first + 1,
                incoming_command_offset=first,
                outgoing_command_offset=first + 1,
                video_frame_offset=first - (2 * j + 1),
                exit_kind="secret" if stat[1].upper().endswith("S") else "normal",
                level_time=stat[2],
                kills=int(stat[4]),
                total_kills=int(stat[5]),
                secrets=int(stat[6]),
                total_secrets=int(stat[7]),
            )
        )
    return segments


def video_frames(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if (
            not cap.isOpened()
            or int(cap.get(3)) != 320
            or int(cap.get(4)) != 240
            or abs(cap.get(5) - 35) > 1e-5
        ):
            raise ValueError("invalid video stream")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for pos in (0, n - 1):
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, pos) or not cap.read()[0]:
                raise ValueError("incomplete video stream")
        return n
    finally:
        cap.release()


def write_json(path, content):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as fh:
        json.dump(content, fh, ensure_ascii=False)
        fh.write("\n")
    os.replace(fh.name, path)


def make_cfg():
    # cap_wipescreen=0 with render_wipescreen=0 drops transition screens.
    assignments = dict(
        cap_soundcommand='"cat > /dev/null"',
        cap_muxcommand='"true"',
        cap_videocommand='"ffmpeg -v error -f rawvideo -pixel_format rgb24 -framerate %r -video_size %wx%h -i - -an -filter_threads 1 -vf scale=320:240:flags=area -c:v libx264 -threads 1 -preset veryfast -crf 22 -g 35 -pix_fmt yuv420p -movflags +faststart -y movie.mp4"',
        cap_fps=35,
        cap_wipescreen=0,
        render_wipescreen=0,
        uncapped_framerate=0,
        hudadd_demoprogressbar=0,
        screen_resolution='"320x240"',
        show_messages=0,
    )
    cfg = CFG.read_text()
    for key, val in assignments.items():
        cfg, n = re.subn(r"(?m)^" + key + r"[ \t]+.*$", f"{key} {val}", cfg)
        if n != 1:
            raise ValueError(f"missing renderer setting {key}")
    return cfg


def run_port(args, tmp, row, iwad, mapwad, complevel, encode):
    for name in ("trace.gst", "levelstat.txt", "analysis.txt"):
        (tmp / name).unlink(missing_ok=True)
    env = dict(os.environ)
    env.update(zip(PORT, ("dummy", "dummy", "software")))
    env.update(
        HOME=str(tmp),
        XDG_CONFIG_HOME=str(tmp),
        XDG_DATA_HOME=str(tmp),
        LD_LIBRARY_PATH=str(args.usr / "lib/x86_64-linux-gnu") + ":" + env.get("LD_LIBRARY_PATH", ""),
        DOOMWADDIR=str(args.usr / "share/dsda-doom"),
        PATH=str(tmp) + ":" + env["PATH"],
    )
    command = [args.dsda, "-iwad", iwad]
    if mapwad:
        command += ["-file", mapwad]
    command += [
        "-complevel",
        str(complevel),
        "-timedemo",
        "replay.lmp",
        "-levelstat",
        "-analysis",
        "-export_ghost",
        "trace.gst",
        "-nomusic",
        "-nosfx",
        "-config",
        "render.cfg",
    ]
    command += ["-viddump", "discard.mkv"] if encode else ["-nodraw"]
    proc = subprocess.run(
        command,
        cwd=tmp,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=max(120, row["num_tics"] / (15 if encode else 100)),
    )
    if proc.returncode:
        raise ValueError(
            "engine exit " + str(proc.returncode) + ": " + proc.stdout[-350:].decode(errors="replace")
        )
    if not re.search(rb"Timed " + str(row["num_tics"]).encode() + rb" gametics", proc.stdout):
        raise ValueError("engine did not consume the annotated command stream")
    return check_simulation(row, tmp)


def prepare_input(ctx, row, tmp):
    with ZipFile(ctx.root / row["archive"]) as z:
        data = z.read(row["member"])
    if hashlib.sha256(data).hexdigest() != row["demo_sha256"]:
        raise ValueError("archive changed")
    (tmp / "replay.lmp").write_bytes(data)
    (tmp / "render.cfg").write_text(ctx.cfg)
    (tmp / "ffmpeg").symlink_to(ctx.ffmpeg)


def find_simulation(ctx, row, iwad, tmp):
    """Find a verified WAD/compatibility pair without rendering any pixels."""
    patches = [None]
    if (
        row["wad"] == "doom"
        and row["start_map"] == 1
        and row["start_episode"] == 1
        and iwad == ctx.shareware
    ):
        patches.insert(0, ctx.e1m1)
    prefer = 2 if row["wad"] == "doom2" or re.search(r"(cl2|v1\.9$)", row["engine"], re.I) else 3
    last_error = None
    for patch in patches:
        for cl in dict.fromkeys([prefer, 2, 3]):
            try:
                parts = run_port(ctx, tmp, row, iwad, patch, cl, False)
                return patch, cl, parts
            except ValueError as exc:
                last_error = exc
    raise ValueError(str(last_error))


def probe_replay(ctx, row, iwad):
    """Headless exit/time/command/segment verification. Frames are not yet encoded."""
    legacy = ctx.legacy.get(row["demo_sha256"])
    if legacy and iwad == ctx.shareware:
        return {
            "complevel": legacy["complevel"],
            "iwad_sha256": legacy["wad_sha256"],
            "map_wad_sha256": legacy["map_sha256"],
            "segments": [
                dict(
                    segment_index=0,
                    map="E1M1",
                    episode=f"dsda-{row['id']}-0",
                    frames=legacy["frames"],
                    video_frame_offset=0,
                    incoming_command_offset=1,
                    outgoing_command_offset=2,
                    level_time=row["time"],
                )
            ],
        }
    with tempfile.TemporaryDirectory(dir=ctx.root / ".render_tmp") as td:
        tmp = Path(td)
        prepare_input(ctx, row, tmp)
        patch, cl, parts = find_simulation(ctx, row, iwad, tmp)
        return {
            "complevel": cl,
            "iwad_sha256": ctx.hashes[iwad],
            "map_wad_sha256": ctx.hashes.get(patch),
            "segments": parts,
        }


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def renderer_context(root=ROOT, doom_wad=None, doom2_wad=None, dsda=None, ffmpeg=None):
    args = SimpleNamespace(
        root=Path(root),
        doom_wad=Path(doom_wad) if doom_wad else None,
        doom2_wad=Path(doom2_wad) if doom2_wad else None,
        dsda=Path(dsda) if dsda else None,
        ffmpeg=ffmpeg,
    )
    args.root = args.root.resolve()
    args.usr = args.root / "tools/usr"
    args.dsda = (args.dsda or args.usr / "games/dsda-doom").resolve(strict=True)
    import imageio_ffmpeg

    found = imageio_ffmpeg.get_ffmpeg_exe()
    args.ffmpeg = Path(args.ffmpeg or found or "ffmpeg").resolve(strict=True)
    args.shareware, args.e1m1 = ASSETS / "doom1.wad", ASSETS / "E1M1.wad"
    args.doom_wad = args.doom_wad.resolve(strict=True) if args.doom_wad else None
    args.doom2_wad = args.doom2_wad.resolve(strict=True) if args.doom2_wad else None
    args.hashes = {p: digest(p) for p in (args.shareware, args.e1m1, args.doom_wad, args.doom2_wad) if p}
    args.cfg = make_cfg()
    args.legacy = {r["source_lmp_sha256"]: r for r in load_rows(LEGACY / "videos.jsonl")}
    for name in ("videos", "render_status", ".render_tmp", ".render_locks"):
        (args.root / name).mkdir(exist_ok=True)
    return args


def available_iwad(ctx, row):
    if row.get("container") == "zdoom" or not command_profile(row):
        return None
    if row["wad"] == "doom2":
        return ctx.doom2_wad
    if row["wad"] == "doom":
        return (ctx.doom_wad or ctx.shareware) if row["start_episode"] == 1 else ctx.doom_wad
    return None
