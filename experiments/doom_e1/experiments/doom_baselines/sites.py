"""Reconstruct the historical E1 sites, with no dependency on a reverse WM."""
from dataclasses import dataclass, field
from pathlib import Path
import sys

import numpy as np

from .data import UVData


@dataclass(frozen=True)
class Site:
    level: str
    session: str
    segment: str
    tick: int
    demo: dict = field(repr=False)
    movie: dict = field(repr=False)

    @property
    def name(self):
        return f"{self.level}_{self.session}_{self.tick}"


def engine_helpers(root: Path):
    """Use the original local DSDA asset and replay adapters, only for evaluation."""
    path = root.resolve()
    sys.path.insert(0, str(path))
    try:
        import uvmax_lower_eval
    finally:
        sys.path.pop(0)
    if uvmax_lower_eval.ROOT.resolve() != path / "data/dsda_human_multimap":
        raise ValueError("Loaded a different Doom environment")
    return uvmax_lower_eval


def sites(uv: UVData, split: str) -> list[Site]:
    if split not in ("dev", "debug90"):
        raise ValueError("Only the existing development and diagnostic sites are supported")
    source = "dev" if split == "dev" else "test"
    engine = engine_helpers(uv.root)
    rows = {(r["session"], r["demo_sha256"]): r for r in uv.catalog.values()
            if r["incoming_command_offset"] == 1 and r["category"] == "UV Max" and r["split"] == source}
    main, extra = [], []
    for level, sid, _, demo, movie in engine.select_cases(engine.ROOT, source, 2, 718, 40):
        if level not in {f"E1M{n}" for n in range(1, 10)}:
            continue
        row = rows[sid, demo["demo_sha256"]]
        if row["level"] != level or movie["outgoing_command_offset"] != row["outgoing_command_offset"]:
            raise ValueError("Site and video metadata disagree")
        lo, hi = 20, row["frames"] - 49
        for t in np.linspace(lo, hi, 5).astype(int)[1:-1]:
            main.append(Site(level, sid, row["id"], int(t), demo, movie))
        if split == "debug90":
            for t in (lo + (hi - lo) // 8, lo + 7 * (hi - lo) // 8):
                extra.append(Site(level, sid, row["id"], t, demo, movie))
    result = main + extra
    if (not result or len({s.name for s in result}) != len(result)
            or split == "debug90" and len(result) != 90):
        raise ValueError("Incomplete or duplicate E1 site list")
    return result
