"""Replay attributed single-player DSDA recordings and publish synchronized RGB segments.

Run from the project virtualenv (cv2 + numpy). The dataset-local DSDA runtime is
0.27.5. The bundled shareware WAD covers episode 1. Supply matching owned
IWADs with --doom-wad and --doom2-wad to render other individual levels.
"""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np

from collections import defaultdict
HERE=Path(__file__).resolve().parent
ROOT=HERE/"data/dsda_human_multimap"
ASSETS=HERE/"data/e1m1_assets"
CFG=HERE/"dsda.cfg"
PORT=("SDL_VIDEODRIVER","SDL_AUDIODRIVER","SDL_RENDER_DRIVER")
HORIZONS=(14,26,53,105)

def digest(path):
    with path.open("rb") as inp:
        return hashlib.file_digest(inp, "sha256").hexdigest()


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def make_cfg():
    # cap_wipescreen=0 with render_wipescreen=0 drops transition screens.
    assignments = dict(cap_soundcommand='"cat > /dev/null"', cap_muxcommand='"true"',
          cap_videocommand='"ffmpeg -v error -f rawvideo -pixel_format rgb24 -framerate %r -video_size %wx%h -i - -an -filter_threads 1 -vf scale=320:240:flags=area -c:v libx264 -threads 1 -preset veryfast -crf 22 -g 35 -pix_fmt yuv420p -movflags +faststart -y movie.mp4"',
          cap_fps=35, cap_wipescreen=0, render_wipescreen=0, uncapped_framerate=0,
          hudadd_demoprogressbar=0, screen_resolution='"320x240"', show_messages=0)
    cfg = CFG.read_text()
    for key, val in assignments.items():
        cfg, n = re.subn(r"(?m)^" + key + r"[ \t]+.*$", f"{key} {val}", cfg)
        if n != 1:
            raise ValueError(f"missing renderer setting {key}")
    return cfg


def prepare_input(ctx, row, tmp):
    with ZipFile(ctx.root / row["archive"]) as z:
        data = z.read(row["member"])
    if hashlib.sha256(data).hexdigest() != row["demo_sha256"]:
        raise ValueError("archive changed")
    (tmp / "replay.lmp").write_bytes(data)
    (tmp / "render.cfg").write_text(ctx.cfg)
    (tmp / "ffmpeg").symlink_to(ctx.ffmpeg)


def renderer_context(root=ROOT, doom_wad=None, doom2_wad=None, dsda=None, ffmpeg=None):
    args = SimpleNamespace(root=Path(root), doom_wad=Path(doom_wad) if doom_wad else None,
                           doom2_wad=Path(doom2_wad) if doom2_wad else None,
                           dsda=Path(dsda) if dsda else None, ffmpeg=ffmpeg)
    args.root = args.root.resolve()
    args.usr = args.root / "tools/usr"
    args.dsda = (args.dsda or args.usr / "games/dsda-doom").resolve(strict=True)
    found = shutil.which("ffmpeg")
    args.ffmpeg = Path(args.ffmpeg or found or "ffmpeg").resolve(strict=True)
    args.shareware, args.e1m1 = ASSETS / "doom1.wad", ASSETS / "E1M1.wad"
    args.doom_wad = args.doom_wad.resolve(strict=True) if args.doom_wad else None
    args.doom2_wad = args.doom2_wad.resolve(strict=True) if args.doom2_wad else None
    args.hashes = {p: digest(p) for p in (args.shareware, args.e1m1, args.doom_wad, args.doom2_wad) if p}
    args.cfg = make_cfg()
    return args

def select_cases(root, split, per_map, seed, max_horizon=max(HORIZONS)):
    manifest = load_rows(root / "training_uv_max.jsonl")
    commands = {r["demo_sha256"]: r for r in load_rows(root / "commands.jsonl")}
    movies = {(r["demo_sha256"], r["segment_index"]): r for r in load_rows(root / "videos.jsonl")}
    by_map = defaultdict(list)
    for r in manifest:
        c = commands[r["demo_sha256"]]
        if (r["split"] != split or r["category"] != "UV Max" or r["source"] != "human-play"
                or r.get("segment_index", 0) != 0 or c["demo_version"] != 109 or r["frames"] < max(175, 35 + max_horizon + 3)):
            continue
        # First map only: clock-to-video alignment is tic-1, with no intermissions.
        movie = movies[r["demo_sha256"], 0]
        assert movie["incoming_command_offset"] == 1 and movie["video_frame_offset"] == 0
        key = hashlib.sha256(f"{seed}-{r['session']}".encode()).hexdigest()
        by_map[r["level"]].append((key, r, c, movie))
    for level, cases in sorted(by_map.items()):
        for key, r, c, movie in sorted(cases, key=lambda x: x[0])[:per_map]:
            # Use disjoint sessions and shared non-spawn starts across all horizons.
            start = 35 + int(key[:12], 16) % (min(350, r["frames"] - max_horizon - 3) - 34)
            yield level, r["session"], start, c, movie


def native_to_wire(motion, flags):
    """Quantize the 16-bit yaw to the original shorttics (v109) angle grid."""
    motion = np.asarray(motion, dtype=np.int32)
    flags = np.asarray(flags, dtype=np.int32)
    if (motion.shape != (len(flags),3) or np.any(np.abs(motion[:,:2])>127)
            or flags.min()<0 or flags.max()>255):
        raise ValueError("Native command outside the Doom wire format")
    turn = np.rint(motion[:,2]/256).astype(np.int32)
    wire = np.column_stack((motion[:,:2],turn,flags)).astype(np.uint8)
    return wire.tobytes()


class ReplayFork:
    def __init__(self, ctx, folder, command, movie):
        self.folder = folder
        self.command = command
        prepare_input(ctx, command, folder)
        self.demo = (folder / "replay.lmp").read_bytes()
        end = 13 + 4 * command["num_tics"]
        if self.demo[0] != 109 or self.demo[end] != 128 or hashlib.sha256(self.demo[:end+1]).hexdigest() != command["recording_sha256"]:
            raise ValueError("Expected verified single-player classic demo")
        self.header, self.original = self.demo[:13], self.demo[13:end]
        self.env = dict(os.environ)
        self.env.update(zip(PORT, ("dummy", "dummy", "software")))
        self.env.update(HOME=str(folder), XDG_CONFIG_HOME=str(folder), XDG_DATA_HOME=str(folder),
                        DOOMWADDIR=str(ctx.usr / "share/dsda-doom"),
                        LD_LIBRARY_PATH=str(ctx.usr / "lib/x86_64-linux-gnu") + ":" + self.env.get("LD_LIBRARY_PATH", ""),
                        PATH=str(folder) + ":" + self.env["PATH"])
        if movie["iwad_sha256"] != ctx.hashes[ctx.shareware]:
            raise ValueError("Unexpected base WAD in replay manifest")
        self.args = [ctx.dsda, "-iwad", ctx.shareware]
        if movie.get("map_wad_sha256"):
            if ctx.hashes[ctx.e1m1] != movie["map_wad_sha256"]:
                raise ValueError("Unexpected map patch in replay manifest")
            self.args += ["-file", ctx.e1m1]
        self.args += ["-complevel", str(movie["complevel"]), "-timedemo", "fork.lmp", "-export_ghost", "fork.gst",
                      "-nomusic", "-nosfx", "-config", "fork.cfg", "-viddump", "discard.mkv"]
        # Store a small uncompressed observation stream. Same software renderer
        # and viewport as the offline movies, letterboxing is done in images().
        cfg = re.sub(r"(?m)^cap_videocommand[ \t]+.*$",
                     'cap_videocommand "ffmpeg -loglevel error -f rawvideo -pixel_format rgb24 -framerate %r '
                     '-video_size %wx%h -i - -an -filter_threads 1 -vf scale=96:72:flags=area '
                     '-threads 1 -f rawvideo -pix_fmt rgb24 -y frames.rgb"', ctx.cfg)
        (folder / "fork.cfg").write_text(cfg)

    def simulate(self, commands):
        # A causal no-op suffix flushes the last observation. With no map change,
        # command index c precedes ghost clock c and corresponds to RGB frame c-1.
        n = len(commands)//4 + 2
        (self.folder/"fork.lmp").write_bytes(self.header + commands + bytes(8) + b"\x80")
        for name in ("frames.rgb", "fork.gst"):
            (self.folder/name).unlink(missing_ok=True)
        p = subprocess.run(self.args, env=self.env, cwd=self.folder, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=90)
        if p.returncode or f"Timed {n} gametics".encode() not in p.stdout:
            raise RuntimeError(f"DSDA failed to replay fork: {p.stdout[-750:]!r}")
        raw = (self.folder/"fork.gst").read_bytes()
        if raw[:8] != bytes.fromhex("0200000001000000"):
            raise ValueError("Unexpected ghost format")
        trace = np.frombuffer(raw[8:], dtype="<i4").reshape(-1, 9)
        video = np.fromfile(self.folder/"frames.rgb", dtype=np.uint8).reshape(-1, 72, 96, 3)
        return trace, video


def executed(block):
    controls = np.frombuffer(block, dtype=np.uint8).reshape(4, 4).astype(np.int32)
    controls[:, :3] = np.frombuffer(block, dtype=np.int8).reshape(4, 4)[:, :3]
    controls[:, 2] *= 256
    return controls


def replay(fork, commands, args, env):
    (fork.folder / "fork.lmp").write_bytes(fork.header + commands + b"\x80")
    proc = subprocess.run(args, env=env, cwd=fork.folder, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=120)
    if proc.returncode or f"Timed {len(commands)//4} gametics".encode() not in proc.stdout:
        raise RuntimeError(proc.stdout[-1000:])


def recent(fork,wire,n_frames):
    import torch
    from uvmax_lower_data import preprocess_bgr

    # Skip the distant prefix's video output. Game simulation still starts from tic zero.
    # ReplayFork appends 2 no-ops. Current movie index is n_commands-2 (third frame from end).
    n=len(wire)//4
    skip=max(0,n-n_frames-48)
    original=fork.args
    if skip:fork.args=original+["-skiptic",str(skip)]
    try:
        _,vid=fork.simulate(wire)
    finally:
        fork.args=original
    raw=vid[-2-n_frames:-2]
    assert len(raw)==n_frames
    return [torch.from_numpy(preprocess_bgr(im[:,:,::-1])) for im in raw]
