import hashlib
import os
import subprocess

import numpy as np

from render_dsda_human_multimap import PORT, prepare_input


def native_to_wire(motion, flags):
    """Quantize the 16-bit yaw to the original shorttics (v109) angle grid."""
    motion = np.asarray(motion, dtype=np.int32)
    flags = np.asarray(flags, dtype=np.int32)
    if (
        motion.shape != (len(flags), 3)
        or np.any(np.abs(motion[:, :2]) > 127)
        or flags.min() < 0
        or flags.max() > 255
    ):
        raise ValueError("Native command outside the Doom wire format")
    turn = np.rint(motion[:, 2] / 256).astype(np.int32)
    wire = np.column_stack((motion[:, :2], turn, flags)).astype(np.uint8)
    return wire.tobytes()


class ReplayFork:
    def __init__(self, ctx, folder, command, movie):
        self.folder = folder
        self.command = command
        prepare_input(ctx, command, folder)
        self.demo = (folder / "replay.lmp").read_bytes()
        end = 13 + 4 * command["num_tics"]
        if (
            self.demo[0] != 109
            or self.demo[end] != 128
            or hashlib.sha256(self.demo[: end + 1]).hexdigest() != command["recording_sha256"]
        ):
            raise ValueError("Expected verified single-player classic demo")
        self.header, self.original = self.demo[:13], self.demo[13:end]
        self.env = dict(os.environ)
        self.env.update(zip(PORT, ("dummy", "dummy", "software")))
        self.env.update(
            HOME=str(folder),
            XDG_CONFIG_HOME=str(folder),
            XDG_DATA_HOME=str(folder),
            DOOMWADDIR=str(ctx.usr / "share/dsda-doom"),
            LD_LIBRARY_PATH=str(ctx.usr / "lib/x86_64-linux-gnu")
            + ":"
            + self.env.get("LD_LIBRARY_PATH", ""),
            PATH=str(folder) + ":" + self.env["PATH"],
        )
        if movie["iwad_sha256"] != ctx.hashes[ctx.shareware]:
            raise ValueError("Unexpected base WAD in replay manifest")
        self.args = [ctx.dsda, "-iwad", ctx.shareware]
        if movie.get("map_wad_sha256"):
            if ctx.hashes[ctx.e1m1] != movie["map_wad_sha256"]:
                raise ValueError("Unexpected map patch in replay manifest")
            self.args += ["-file", ctx.e1m1]
        self.args += [
            "-complevel",
            str(movie["complevel"]),
            "-timedemo",
            "fork.lmp",
            "-export_ghost",
            "fork.gst",
            "-nomusic",
            "-nosfx",
            "-config",
            "fork.cfg",
            "-viddump",
            "discard.mkv",
        ]


def replay(fork, commands, args, env):
    (fork.folder / "fork.lmp").write_bytes(fork.header + commands + b"\x80")
    proc = subprocess.run(
        args, env=env, cwd=fork.folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120
    )
    if proc.returncode or f"Timed {len(commands) // 4} gametics".encode() not in proc.stdout:
        raise RuntimeError(proc.stdout[-1000:])
