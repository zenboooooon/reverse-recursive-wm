"""Compare paired temperature and repulsion sweeps on the same held-out starts."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from e1_fixed10 import SENSOR_OUT
from e1_fixed10_compare_sampling import compare, load_run
from runtime import write


def report():
    rows = []
    starts = None
    summary = {}
    models = (("Transformer", ""), ("操作読み出し拡散", "_history_diffusion"),
              ("補助損失付きTransformer", "_overlap_transformer"))
    for label, suffix in models:
        root = SENSOR_OUT.with_name(SENSOR_OUT.name + suffix)
        high, low = [root / f"sampling_t{t}_k256_repulsion_0.05" for t in (1, 0.1)]
        run = {}
        warm_successes = set()
        for temperature, strength in ((1, .05), (.1, .05), (.1, .20), (.1, .50)):
            src = root / f"sampling_t{temperature:g}_k256_repulsion_{strength:g}"
            ref = high if strength == .05 else low
            paired = compare(ref, src)
            ident, cases = load_run(src)
            assert ident["temperature"] == temperature and ident["repulsion_strength"] == strength
            keys = sorted(cases)
            if starts is None:
                starts = keys
            if keys != starts:
                raise ValueError("Mismatched evaluation starts")
            hits = [sum(o["reached"] for o in cases[k]["outcomes"]) for k in keys]
            successes = {k for k, n in zip(keys, hits, strict=True) if n}
            if temperature == 1:
                warm_successes = successes
            unique = [len(set(cases[k]["commands"])) for k in keys]
            rows.append((f"{label}　{temperature:g} / {strength:.2f}", hits))
            run[src.name] = dict(
                **paired["totals"]["guided"], temperature=temperature, repulsion_strength=strength,
                compared_to=ref.name, gained=paired["paired"]["any"]["gained"],
                lost=paired["paired"]["any"]["lost"], distinct_commands_mean=float(np.mean(unique)),
                gained_vs_warm=len(successes - warm_successes), lost_vs_warm=len(warm_successes - successes),
                distinct_commands_median=float(np.median(unique)), success_counts=hits,
                checkpoint_step=ident["checkpoint_step"], run_id=ident["run_id"])
        summary[label] = run
    out = SENSOR_OUT.with_name(SENSOR_OUT.name + "_overlap_transformer")
    write(out / "temperature_comparison.json", dict(starts=starts, models=summary))

    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"]})
    fig, ax = plt.subplots(figsize=(13, 6), layout="constrained")
    counts = np.array([counts for _, counts in rows])
    colors = plt.get_cmap("viridis").copy()
    colors.set_bad("#ebedef")
    img = ax.imshow(np.ma.masked_equal(np.log2(1 + counts), 0), cmap=colors,
                    norm=Normalize(0, np.log2(257)), aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    levels = [k[0] for k in starts]
    for i in range(1, len(levels)):
        if levels[i-1] != levels[i]:
            ax.axvline(i-.5, color="white", lw=2)
    ax.set_xticks([np.mean([i for i, l in enumerate(levels) if l==level]) for level in sorted(set(levels))],
                  sorted(set(levels)))
    for j in (3.5, 7.5):
        ax.axhline(j, color="white", lw=2)
    ax.set_title("各地点で目標に届いた候補数（256本中）", loc="left", weight="bold")
    ax.set_ylabel("モデル　温度 / 反発強度")
    ax.set_xlabel("各列が同じ1地点。各マップ6地点。灰色は到達0本。")
    ticks = [1, 4, 16, 64, 256]
    bar = fig.colorbar(img, ax=ax, ticks=np.log2(1 + np.array(ticks)), shrink=.82)
    bar.ax.set_yticklabels(ticks)
    bar.set_label("実到達した候補数")
    fig.savefig(out / "temperature_coverage.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    report()
