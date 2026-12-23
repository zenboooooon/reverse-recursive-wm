"""Materialize synchronized DSDA human RGB/depth/enemy observations for the reverse WM."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import tempfile
import zlib

import cv2
import numpy as np

from render_dsda_human_multimap import ROOT, renderer_context, prepare_input, available_iwad, run_port, load_rows

SIZE = 196
HEIGHT = 147


def capture(job):
    root, demo, rows = job
    dest = root / demo["demo_sha256"]
    if dest.is_dir():
        return
    cv2.setNumThreads(1)
    ctx = renderer_context(dsda=root / "engine/dsda-doom")
    iwad = available_iwad(ctx, demo)
    first = rows[0]
    legacy = ctx.legacy.get(demo["demo_sha256"], {})
    patch_hash = first.get("map_wad_sha256", legacy.get("map_sha256"))
    patch = ctx.e1m1 if patch_hash else None
    if patch and ctx.hashes[patch] != patch_hash:
        raise ValueError("Unexpected map WAD " + str(patch_hash))
    cl = first.get("complevel", legacy.get("complevel"))
    with tempfile.TemporaryDirectory(dir=root) as td:
        tmp = Path(td)
        prepare_input(ctx, demo, tmp)
        sensor = tmp / "sensor.bin"
        os.environ["DSDA_SENSOR_FILE"] = str(sensor)
        try:
            parts = run_port(ctx, tmp, demo, iwad, patch, cl, True)
        finally:
            os.environ.pop("DSDA_SENSOR_FILE", None)
        movie = cv2.VideoCapture(str(tmp / "movie.mp4"), cv2.CAP_FFMPEG,
                                 [cv2.CAP_PROP_N_THREADS, 1])
        count = int(movie.get(cv2.CAP_PROP_FRAME_COUNT))
        dims = np.fromfile(sensor, dtype="<u4", count=2)
        if tuple(dims) != (320, 240) or sensor.stat().st_size != 8 + count * 320 * 240 * 4:
            raise ValueError(f"Sensor/movie mismatch for {demo['id']} ({count} frames)")
        raw = np.memmap(sensor, dtype="<u2", mode="r", offset=8, shape=(count,240,320,2))
        output = tmp / "packed"
        output.mkdir()
        for row in rows:
            part = parts[row.get("segment_index", 0)]
            start, n = row.get("video_frame_offset", 0), row["frames"]
            if (part["map"] != row["level"] or start != part["video_frame_offset"]
                    or part["incoming_command_offset"] != row["incoming_command_offset"]
                    or start+n > count or ("bank" not in row and n != part["frames"])):
                raise ValueError(f"Segment alignment failed for {row['id']}")
            movie.set(cv2.CAP_PROP_POS_FRAMES, start)
            offsets = np.zeros((n, 3), dtype=np.int64)
            with (output / (row["id"] + ".pack")).open("wb") as stream:
                for i in range(n):
                    ok, bgr = movie.read()
                    if not ok:
                        raise ValueError("Short capture")
                    small = cv2.resize(bgr, (SIZE,HEIGHT), interpolation=cv2.INTER_AREA)
                    ok, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY,95])
                    if not ok:
                        raise IOError("JPEG encode failed")
                    dm = cv2.resize(raw[start+i], (SIZE,HEIGHT), interpolation=cv2.INTER_NEAREST_EXACT)
                    depth = np.minimum(dm[:,:,0] // 8, 255).astype(np.uint8)
                    aux = zlib.compress(depth.tobytes() + np.packbits(dm[:,:,1]).tobytes(), 1)
                    offsets[i,0] = stream.tell()
                    stream.write(jpeg)
                    offsets[i,1] = stream.tell()
                    stream.write(aux)
                    offsets[i,2] = stream.tell()
            np.save(output / (row["id"] + ".npy"), offsets)
        movie.release()
        output.rename(dest)


class Frames:
    def __init__(self, path):
        self.index = np.load(path.with_suffix(".npy"))
        self.data = np.memmap(path, dtype=np.uint8, mode="r")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        a,b,c = self.index[i]
        rgb = cv2.imdecode(self.data[a:b], cv2.IMREAD_COLOR)[:,:,::-1]
        aux = np.frombuffer(zlib.decompress(self.data[b:c]), np.uint8)
        pixels = SIZE*HEIGHT
        frame = np.zeros((5,SIZE,SIZE), dtype=np.uint8)
        crop = frame[:, (SIZE-HEIGHT)//2:(SIZE-HEIGHT)//2+HEIGHT]
        crop[:3] = rgb.transpose(2,0,1)
        crop[3] = aux[:pixels].reshape(HEIGHT,SIZE)
        crop[4] = np.unpackbits(aux[pixels:],count=pixels).reshape(HEIGHT,SIZE)*255
        return frame
