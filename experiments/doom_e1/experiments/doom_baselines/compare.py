"""Pair complete systems at the same Doom starts and static goals."""
import argparse
import json
from pathlib import Path

from .replay import summarize


def read_system(folder: Path):
    def read(name):
        return json.loads((folder / name).read_text())

    info = read("system.json")
    identity = read("identity.json")
    summary = read("summary.json")
    excluded = read("excluded.json")
    spec = info["spec"]
    if info["swap"] or info["step"] <= 0:
        raise ValueError(f"{folder}: swapped goals or untrained weights")
    rows = [read(name + ".json") for name in info["sites"] if name not in excluded]
    if not rows or len(rows) != summary["count"] or summarize(rows)["selected"] != summary["selected"]:
        raise ValueError(f"{folder}: inconsistent site summaries")
    paired = {r["site"]: (r["start"], r["target"]) for r in rows}
    if len(paired) != len(rows) or any(r["goal"] != r["site"] for r in rows):
        raise ValueError(f"{folder}: duplicate sites or changed goal")
    # Different candidate counts are allowed under a common latency target.
    contract = dict(sites=paired, excluded=sorted(excluded), probe=identity["probe"],
                    split=info["split"], hardware=info["hardware"], seed=info["seed"],
                    budget=info.get("budget_ms"), channels=spec["config"]["channels"],
                    horizon=spec["config"]["horizon"], history=spec["config"]["history"])
    return contract, info, summary


def table(folders):
    systems = [read_system(folder) for folder in folders]
    contract = systems[0][0]
    for folder, (other, _, _) in zip(folders, systems):
        if other != contract:
            raise ValueError(f"{folder}: sites, replay state, goals, seed, hardware or budget differ")
    lines = [f"**{contract['split']}**　共通{len(contract['sites'])}地点　除外{len(contract['excluded'])}地点",
             "", "| 手法 | 構成 | 学習seed | 更新 | K | 選択成功率 | マップ均等 | 開始圏外 | 中央値ms | p95 ms | 超過率 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def rate(p):
        return "—" if p is None else f"{p:.1%}"
    for _, info, s in systems:
        spec = info["spec"]
        variant = spec["config"].get("profile", "common")
        if info["options"]:
            variant += " " + ", ".join(f"{k}={v}" for k, v in info["options"].items())
        lines.append(f"| {spec['model']} | {variant} | {spec['seed']} | {info['step']} "
                     f"| {info['candidates']} | {rate(s['selected'])} | {rate(s['map_mean_selected'])} "
                     f"| {rate(s['outside_selected'])} | {s['median_ms']:.2f} | {s['p95_ms']:.2f} "
                     f"| {rate(s.get('over_budget'))} |")
    budget = contract["budget"]
    lines += ["", "時間上限なし。各方式の計算時間も参照。" if budget is None else
              f"時間目標 {budget} ms。超過分も成功率に含む。"]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replays", type=Path, nargs="+")
    print(table(parser.parse_args().replays))
