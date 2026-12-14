"""Random access to 35 Hz human-play UV Max images and synchronized controls."""
import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "data/dsda_human_multimap/training_uv_max.jsonl"
CACHE = HERE / "data/uvmax_lower_96"
FORMAT = "uvmax-rgb96-jpeg95-v1"
STAGES = np.array([0, 53, 26, 14])
HISTORY = np.array([-12, -8, -4, 0])


def preprocess_bgr(image):
    """Raw 4:3 BGR observation to letterboxed RGB CHW, same JPEG codec as training."""
    small = cv2.resize(image, (96, 72), interpolation=cv2.INTER_AREA)
    return decode_frame(encode_frame(small))


def encode_frame(bgr):
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise IOError("JPEG encoding failed")
    return encoded


def decode_frame(data):
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None or img.shape != (72, 96, 3):
        raise IOError("Bad RGB cache frame")
    out = np.zeros((3, 96, 96), np.uint8)
    out[:, 12:84] = img[:, :, ::-1].transpose(2, 0, 1)
    return out


def source_frames(root, row):
    if "bank" in row:
        bank = np.load(root / row["bank"], mmap_mode="r")
        if bank.shape != (row["frames"], 3, 192, 192):
            raise ValueError(f'Incorrect original bank shape for {row["id"]}')
        for im in bank:
            yield cv2.resize(im[::-1, 24:168].transpose(1, 2, 0), (96, 72), interpolation=cv2.INTER_AREA)
        return
    cap = cv2.VideoCapture(str(root / row["video"]), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        first = row.get("video_frame_offset", 0)
        if not cap.isOpened() or (first and not cap.set(cv2.CAP_PROP_POS_FRAMES, first)):
            raise IOError(f'Could not seek {row["id"]}')
        for _ in range(row["frames"]):
            ok, bgr = cap.read()
            if not ok or bgr.shape != (240, 320, 3):
                raise IOError(f'Could not read {row["id"]}')
            yield cv2.resize(bgr, (96, 72), interpolation=cv2.INTER_AREA)
    finally:
        cap.release()


def prepare_segment(job):
    root, cache, row = job
    cv2.setNumThreads(1)
    n = row["frames"]
    key = row["id"]
    dest = cache / "segments" / key
    signature = sha256((FORMAT + json.dumps(row, sort_keys=True)).encode()).hexdigest()
    result = {field: row[field] for field in ("id", "split", "session", "source", "category", "level", "frames", "demo_sha256")}
    result.update(signature=signature)
    if dest.is_dir():
        with np.load(dest / "timing.npz", allow_pickle=False) as d:
            if str(d["signature"]) != signature or d["offsets"][-1] != (dest / "rgb.jpgpack").stat().st_size:
                raise ValueError(f"Incompatible cached segment {key}")
        return result
    begin = row["incoming_command_offset"]
    if begin < 0 or row["outgoing_command_offset"] != begin + 1:
        raise ValueError(f"Unexpected incoming/target action alignment {key}")
    with np.load(root / row["commands"], allow_pickle=False) as c:
        buttons = np.array(c["buttons8"][begin:begin+n+1], dtype=np.uint8)
        valid = c["valid"][begin:begin+n+1] if "valid" in c else np.ones(n+1, dtype=bool)
    if buttons.shape != (n+1, 8) or valid.shape != (n+1,) or not np.isin(buttons, [0,1]).all():
        raise ValueError(f"Invalid controls {key}")
    with TemporaryDirectory(dir=cache) as tmp:
        out = Path(tmp) / key
        out.mkdir()
        offsets = np.zeros(n+1, dtype=np.int64)
        with (out / "rgb.jpgpack").open("wb") as stream:
            for i, small in enumerate(source_frames(root, row)):
                buf = encode_frame(small)
                stream.write(buf)
                offsets[i+1] = stream.tell()
        if not np.all(np.diff(offsets) > 0):
            raise IOError(f"Incomplete frames {key}")
        np.savez_compressed(out / "timing.npz", offsets=offsets, buttons=buttons,
                            valid=valid.astype(bool), signature=signature)
        os.rename(out, dest)
    return result


def prepare(source=SOURCE, cache=CACHE, workers=12):
    source, cache = Path(source), Path(cache)
    raw = source.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    splits = {r["session"]:r["split"] for r in rows}
    if any(r["source"]!="human-play" or r["category"]!="UV Max" or r["fps"]!=35 or
           r["split"]!=splits[r["session"]] or r["frames"]<=117 for r in rows):
        raise ValueError("Unexpected provenance, split or segment extent")
    if len(splits)!=452 or len(rows)!=len({r["id"] for r in rows}):
        raise ValueError("Expected the complete, deduplicated 452-run UV Max snapshot")
    (cache/"segments").mkdir(parents=True,exist_ok=True)
    jobs = [(source.parent,cache,r) for r in rows]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        segments = []
        for i,result in enumerate(pool.map(prepare_segment,jobs,chunksize=1),start=1):
            segments.append(result)
            if i%50==0:
                print(f"converted {i}/{len(rows)}",flush=True)
    metadata = dict(format=FORMAT, source="human-play", fps=35, manifest_sha256=sha256(raw).hexdigest(),
                    button_order=["forward","backward","left","right","turn_left","turn_right","attack","use"],
                    segments=segments)
    with NamedTemporaryFile("w",dir=cache,delete=False) as handle:
        json.dump(metadata,handle)
    os.replace(handle.name,cache/"index.json")
    prepare_native(source,cache)
    print(f"ready: {len(segments)} segments, {len(splits)} runs",flush=True)



def prepare_native(source=SOURCE, cache=CACHE):
    """Attach original (including legacy) ticcmd labels by verified demo digest."""
    source, cache = Path(source), Path(cache)
    index = json.loads((cache/"index.json").read_text())
    raw_manifest = source.read_bytes()
    fingerprint = sha256(raw_manifest).hexdigest()
    if index["manifest_sha256"] != fingerprint:
        raise ValueError("Native command source disagrees with RGB index")
    source_rows = [json.loads(line) for line in raw_manifest.splitlines()]
    with (source.parent/"commands.jsonl").open() as f:
        commands = {}
        for line in f:
            record = json.loads(line)
            for digest in [record["demo_sha256"]]+[a["demo_sha256"] for a in record.get("aliases", [])]:
                commands[digest] = record
    native = cache/"native"
    native.mkdir(exist_ok=True)
    files = {}
    fields = ("forward", "side", "angleturn", "button_flags")
    for r in source_rows:
        record = commands[r["demo_sha256"]]
        if record["recording_sha256"] != r["session"]:
            raise ValueError(f'Inconsistent recording identity {r["id"]}')
        begin, n = r["incoming_command_offset"], r["frames"]
        sl = slice(begin,begin+n+1)
        with np.load(source.parent/record["commands"],allow_pickle=False) as a:
            tics = np.column_stack([a[key][sl] for key in fields]).astype(np.int16)
            native_valid = a["valid"][sl]
            binary = a["buttons8"][sl]
        with np.load(cache/"segments"/r["id"]/"timing.npz",allow_pickle=False) as timing:
            if (tics.shape != (n+1,4) or not np.array_equal(binary[native_valid],timing["buttons"][native_valid])
                    or not np.array_equal(native_valid,timing["valid"])):
                raise ValueError(f'Native ticcmd is not aligned with RGB controls for {r["id"]}')
        dest = native/(r["id"]+".npz")
        with NamedTemporaryFile(dir=native, delete=False) as handle:
            np.savez_compressed(handle,ticcmd=tics)
        os.replace(handle.name,dest)
        files[r["id"]] = sha256(dest.read_bytes()).hexdigest()
    meta = dict(manifest_sha256=fingerprint, files=files, columns=fields)
    with NamedTemporaryFile("w",dir=cache,delete=False) as handle:
        json.dump(meta,handle)
    os.replace(handle.name,cache/"native.json")


@lru_cache(maxsize=48)
def read_native(path):
    """Native int16 [N+1,4]. Row i is incoming to frame i; row i+1 is outgoing."""
    with np.load(path.parent.parent/"native"/(path.name+".npz"),allow_pickle=False) as f:
        return f["ticcmd"]


@lru_cache(maxsize=48)
def read_segment(path):
    with np.load(path/"timing.npz",allow_pickle=False) as d:
        offsets, buttons, valid = d["offsets"],d["buttons"],d["valid"]
    return np.memmap(path/"rgb.jpgpack",mode="r",dtype=np.uint8), offsets, buttons, valid


MIN_HORIZON = 105
MAX_HORIZON = 245


def stage_tics(horizon):
    """Integer tic locations at half and quarter duration, rounding halves up."""
    return (horizon + 1) // 2, (horizon + 2) // 4


@lru_cache(maxsize=4)
def sampled_horizons(seed, split, epoch, count):
    # Stateless across workers and restarts. Dev indices keep one reference each.
    split_id = ("train", "dev", "test", "all").index(split)
    rng = np.random.default_rng([seed, split_id, epoch])
    return rng.integers(MIN_HORIZON, MAX_HORIZON + 1, size=count, dtype=np.int16)


class UVMaxWindows:
    """Each row stays in a single map. Incoming button for image i precedes its outgoing target."""
    def __init__(self, cache_dir=CACHE, split="train", stride=14, *, variable_horizon=False, seed=17):
        self.variable_horizon = variable_horizon
        self.seed = seed
        self.cache_dir, self.split, self.stride = Path(cache_dir), split, int(stride)
        if split not in ("train","dev","test","all") or self.stride<1:
            raise ValueError("Unknown split or invalid stride")
        meta=json.loads((self.cache_dir/"index.json").read_text())
        if meta["format"]!=FORMAT or meta["source"]!="human-play":
            raise ValueError("Unknown cached data format")
        self.fingerprint=meta["manifest_sha256"]
        if json.loads((self.cache_dir/"native.json").read_text())["manifest_sha256"] != self.fingerprint:
            raise ValueError("Native commands are missing or have different recording identities")
        self.rows=[r for r in meta["segments"] if split=="all" or r["split"]==split]
        max_h = MAX_HORIZON if variable_horizon else MIN_HORIZON
        self.ends = np.cumsum([max(0, (r["frames"] - 1 - max_h - 12) // self.stride + 1)
                               for r in self.rows]).tolist()

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self,index):
        import torch
        epoch, index = index if isinstance(index, tuple) else (0, index)
        if not 0<=index<len(self):
            raise IndexError(index)
        segment=bisect_right(self.ends,index)
        row=self.rows[segment]
        t=12+(index-(self.ends[segment-1] if segment else 0))*self.stride
        path=self.cache_dir/"segments"/row["id"]
        packed,offsets,buttons,valid=read_segment(path)
        tics=read_native(path)
        horizon, stages = MIN_HORIZON, STAGES
        if self.variable_horizon:
            horizons = sampled_horizons(self.seed, self.split, epoch, len(self))
            horizon = int(horizons[index])
            stages = np.array([0, *stage_tics(horizon), 14])
        hist=t+stages[:,None]+HISTORY[None,:]
        indices=np.r_[hist.reshape(-1),t+horizon]
        def frame(i):
            return decode_frame(packed[offsets[i]:offsets[i+1]])
        images=np.stack([frame(i) for i in indices])
        target=slice(t+1,t+15)
        return dict(horizon_tics=torch.tensor(horizon), history_rgb=torch.from_numpy(images[:-1].reshape(4,4,3,96,96)),
                    hist_buttons=torch.from_numpy(buttons[hist]),hist_valid=torch.from_numpy(valid[hist]),
                    goal_rgb=torch.from_numpy(images[-1]),target=torch.from_numpy(buttons[target]),
                    target_valid=torch.from_numpy(valid[target]),
                    hist_ticcmd=torch.from_numpy(tics[hist]), target_ticcmd=torch.from_numpy(tics[target]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--cache",type=Path,default=CACHE)
    parser.add_argument("--workers",type=int,default=12)
    parser.add_argument("--native-only",action="store_true")
    args=parser.parse_args()
    if args.native_only:
        prepare_native(args.source,args.cache)
    else:
        prepare(args.source,args.cache,args.workers)
