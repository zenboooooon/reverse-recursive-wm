"""Fetch and verify the original DINOv2 ViT-S/14 weights, with an optional local cache."""

import os
import shutil
import urllib.request
from pathlib import Path

from axes_dino import SHA, WEIGHTS
from render_dsda_human_multimap import digest

URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"


def ensure():
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    if not WEIGHTS.exists():
        tmp = WEIGHTS.with_suffix(".partial")
        if os.environ.get("DINO_WEIGHTS"):
            shutil.copyfile(Path(os.environ["DINO_WEIGHTS"]).expanduser(), tmp)
        else:
            with urllib.request.urlopen(URL, timeout=120) as data, tmp.open("wb") as out:
                shutil.copyfileobj(data, out)
        if digest(tmp) != SHA:
            raise ValueError("Unexpected DINOv2 download. Check DINO_WEIGHTS.")
        tmp.replace(WEIGHTS)
    if digest(WEIGHTS) != SHA:
        raise ValueError(f"Wrong digest for {WEIGHTS}")
    print("Verified", WEIGHTS)


if __name__ == "__main__":
    ensure()
