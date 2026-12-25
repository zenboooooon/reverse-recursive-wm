"""Eight real next views from a shared four-frame prefix, for D scoring only."""

import numpy as np
import torch

from axes_tps_render import BANK
from commands import index, records

DEST = BANK / "branches"


class ScreenSwaps:
    def __init__(self):
        self.rows = index("branch_indices")
        assert len(self.rows) == 4320
        for r in self.rows:
            original = records()[r["segment"]]
            assert original["split"] == r["split"] == "train" and r["branches"] == 8
            assert original["demo_sha256"] == r["demo_sha256"] and original["session"] == r["session"]

        rng = np.random.default_rng(17)
        self.held = set()
        for level in sorted({r["level"] for r in self.rows}):
            sessions = sorted({r["session"] for r in self.rows if r["level"] == level})
            assert len(sessions) == 20
            self.held.update(rng.choice(sessions, 4, replace=False))
        self.rows = [r for r in self.rows if r["session"] not in self.held]
        assert len(self.rows) == 3456

    def sample(self, seed, step, horizon=1):
        rng = np.random.default_rng([seed, step, 718])
        starts, ends, commands = [], [], []
        for i in rng.choice(len(self.rows), 4, replace=False):
            p = DEST / self.rows[i]["directory"]
            order = rng.permutation(8)
            starts.append(np.load(p / "history.npy"))
            ends.append(np.load(p / "future.npy", mmap_mode="r")[order, :horizon])
            commands.append(np.load(p / "actions.npy")[order, : 4 + horizon])
        return [torch.from_numpy(np.stack(x)).cuda() for x in (starts, ends, commands)]
