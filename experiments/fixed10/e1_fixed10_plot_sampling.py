"""Plot paired executed trajectories for specified starts using the path-spread archives."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator
import numpy as np

from endpoint_probe import TARGET, execute
from replay import ROOT, ReplayFork, renderer_context, select_cases


def plot(baseline, guided, cases, labels, title, output):
    ctx = renderer_context(ROOT, dsda=TARGET / "dsda-probe")
    demos = {(level, sid): (demo, movie) for level, sid, _, demo, movie in
             select_cases(ROOT, "test", 2, 718, 40)}
    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
                         "axes.unicode_minus": False, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(len(cases), 2, squeeze=False, figsize=(10, 4.05 * len(cases) + 1.5),
                             layout="constrained")
    fig.suptitle(title, weight="bold", fontsize=16)
    colors = ("#687b97", "#c64316")
    for axrow, case in zip(axes, cases, strict=True):
        level, sid, tick = case["map"], case["session"], case["start"]
        stem = f"{level}_{sid}_{tick}"
        demo, movie = demos[level, sid]
        with TemporaryDirectory() as tmp:
            fork = ReplayFork(ctx, Path(tmp), demo, movie)
            cut = 4 * (tick + movie["outgoing_command_offset"])
            start, target = execute(fork, fork.original[:cut], fork.original[cut:cut+160],
                                    fork.original[cut+160:cut+168])
        origin, goal = (np.array([s["x"], s["y"]]) / 65536 for s in (start, target))
        points = [origin[None], (goal - 36)[None], (goal + 36)[None]]
        for ax, pool, arm, label in zip(axrow, (baseline, guided), ("baseline", "guided"), labels, strict=True):
            r = json.loads((pool / "cases" / f"{stem}.json").read_text())
            with np.load(guided / "path_spread" / arm / f"{stem}.npz") as data:
                keys = [hashlib.sha256(bytes.fromhex(w)).hexdigest() for w in r["commands"]]
                if keys != data["keys"].tolist():
                    raise ValueError(f"Command identities differ at {stem}")
                paths = data["paths"]
            if not np.all(paths[:, :, 2] == start["map"]):
                raise ValueError("Cannot overlay a map transition on a single coordinate plane")
            xy = np.concatenate((np.broadcast_to(origin, (len(paths), 1, 2)), paths[:,:,:2] / 65536), axis=1)
            points.append(xy.reshape(-1, 2))
            reached = np.array([o["reached"] for o in r["outcomes"]])
            for mask, color, width, alpha in ((~reached, colors[0], .6, .22), (reached, colors[1], 1.8, .9)):
                if mask.any():
                    ax.add_collection(LineCollection(xy[mask], colors=color, lw=width, alpha=alpha))
                    ax.scatter(*xy[mask, -1].T, s=5, color=color, alpha=alpha, linewidths=0)
            ax.add_patch(Circle(goal, 36, fill=False, ls="--", edgecolor="#c38911", lw=1.3))
            ax.scatter(*origin, s=50, marker="s", facecolor="white", edgecolor="#173047", zorder=6)
            ax.scatter(*goal, s=105, marker="*", facecolor="#ffd359", edgecolor="#173047", zorder=7)
            ax.set_title(f"{level}・開始 {tick}　{label}　到達 {reached.sum()}/{len(paths)}", fontsize=11)
            ax.set_aspect("equal")
            ax.grid(alpha=.2)
            ax.set_xlabel("X（マップ単位）")
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(5))
        axrow[0].set_ylabel("Y（マップ単位）")
        pts = np.concatenate(points)
        center = (pts.min(0) + pts.max(0)) / 2
        radius = np.ptp(pts, axis=0).max() * .55
        for ax in axrow:
            ax.set_xlim(center[0]-radius, center[0]+radius)
            ax.set_ylim(center[1]-radius, center[1]+radius)
    handles = [Line2D([], [], color=colors[0], label="未到達"), Line2D([], [], color=colors[1], label="到達"),
               Line2D([], [], marker="s", mec="#173047", mfc="white", ls="", label="開始"),
               Line2D([], [], marker="*", ms=12, mec="#173047", mfc="#ffd359", ls="", label="目標"),
               Line2D([], [], ls="--", color="#c38911", label="目標からXY距離36")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("guided", type=Path)
    parser.add_argument("case_comparison", type=Path, help="Paired result whose starts are to be plotted")
    parser.add_argument("output", type=Path)
    parser.add_argument("--changes", nargs="+", choices=("gained_cases", "lost_cases"), default=["gained_cases"])
    parser.add_argument("--title", required=True)
    args = parser.parse_args()
    p = json.loads(args.case_comparison.read_text())["paired"]["any"]
    cases = [case for group in args.changes for case in p[group]]
    if cases:
        plot(args.baseline, args.guided, cases, ["反発なし", "反発あり"], args.title, args.output)
