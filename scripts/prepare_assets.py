"""Seed the pinned PySuperTuxKart2 cache before any game workers start."""
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
from urllib.request import urlopen

from platformdirs import user_cache_path


FILENAME = "SuperTuxKart-1.5-src.tar.gz"
URL = f"https://github.com/supertuxkart/stk-code/releases/download/1.5/{FILENAME}"
ARCHIVE_SHA256 = "33cf8841e4ff4082d80b9248014295bbbea61d14683e86dff100e3ab8f7b27cb"
FILES = {
    "tracks/lighthouse/track.xml": "6b4af42aeffe7b2675b8b719a75806d195bb4686127a28ab93b0f4e3977d0a6a",
    "tracks/lighthouse/scene.xml": "bf6d3d94da69b03377b5cb5ca2d60acd61f132a1e132f87ccf2427ed0bcbf62e",
    "karts/tux/kart.xml": "052b791c26dafa42d001ecd065815dd45754251f94f88a672cc3bd68ab578f9b",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(cache):
    release = cache / "1.5"
    marker = release / "__downloaded__.txt"
    if not marker.is_file():
        archive = cache / FILENAME
        if not archive.is_file() or sha256(archive) != ARCHIVE_SHA256:
            local = os.environ.get("STK_ASSET_ARCHIVE")
            print(f"Reading STK 1.5 assets from {local or URL}", flush=True)
            # Keep partial downloads out of the filename used by the game wheel.
            with tempfile.TemporaryDirectory(dir=cache) as directory:
                tmp = Path(directory) / FILENAME
                source = Path(local).open("rb") if local else urlopen(URL, timeout=120)
                with source, tmp.open("wb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
                if sha256(tmp) != ARCHIVE_SHA256:
                    raise RuntimeError(f"Wrong SHA256 for {FILENAME}. Expected {ARCHIVE_SHA256}")
                os.replace(tmp, archive)

        # Match the wheel's 1.5/data cache. Pre-extract so no game worker
        # attempts its own download during graphics initialization.
        print(f"Extracting STK assets into {release}", flush=True)
        release.mkdir(exist_ok=True)
        with tarfile.open(archive, "r|gz") as source:
            for member in source:
                parts = Path(member.name).parts
                if parts[:2] == ("SuperTuxKart-1.5-src", "data"):
                    member.name = str(Path(*parts[1:]))
                    source.extract(member, release, filter="data")

    for name, expected in FILES.items():
        path = release / "data" / name
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"Missing or changed game asset: {path}. "
                               "Set STK_CACHE_HOME to a fresh directory and rerun setup.")
    if not marker.is_file():
        marker.write_text("done")
        if "STK_ASSET_ARCHIVE" not in os.environ:
            archive.unlink()


if __name__ == "__main__":
    cache = user_cache_path("PySuperTuxKart2", "bpiwowar")
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(cache)
