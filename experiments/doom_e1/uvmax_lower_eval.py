"""Paired closed-loop UV Max tracking on held-out human-play demo prefixes using DSDA-Doom."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import cv2
import numpy as np
import torch


from render_dsda_human_multimap import PORT, ROOT, digest, load_rows, prepare_input, renderer_context, write_json

HORIZONS = (14, 26, 53, 105)
# Eight labels encode signs rather than analog magnitudes. Use a fixed shared
# mapping and replay the projected human labels as a separate control.
# Nonzero absolute medians over training sessions, converted to v109 wire units.
FORWARD, SIDE, TURN = 50, 40, 2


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
