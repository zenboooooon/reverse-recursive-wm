"""Compare paired K=256 held-out game replays from two samplers on a frozen policy."""
import argparse
import json
import math
from pathlib import Path

from runtime import write


K = 256
POSITION_RADIUS = 36   # Same XYZ endpoint distance, in Doom units, as e1_fixed10_eval.endpoint.
METRICS = ("any", "position_only", "trajectory_selected", "endpoint_selected")
COMMON_IDENTITY = ("run_id", "checkpoint_step", "checkpoint_sha256", "seed", "goal_actions")


def load_run(directory):
    summary = json.loads((directory / "summary.json").read_text())
    if summary["split"] != "heldout" or summary["cases"] != 54:
        raise ValueError(f"{directory}: expected the 54 held-out starts")
    identity = summary["identity"]
    if not math.isfinite(identity["temperature"]) or identity["temperature"] <= 0 or identity["goal_actions"] is not False:
        raise ValueError(f"{directory}: expected masked goals and a positive temperature")
    cases = {}
    for path in sorted((directory / "cases").glob("*.json")):
        record = json.loads(path.read_text())
        key = (record["map"], record["session"], record["start"])
        if key in cases or record["identity"] != identity:
            raise ValueError(f"{path}: duplicate start or inconsistent evaluation identity")
        if any(len(record[field]) != K for field in ("commands", "outcomes", "trajectory_costs", "costs")):
            raise ValueError(f"{path}: expected exactly {K} candidates")
        cases[key] = record
    if len(cases) != summary["cases"]:
        raise ValueError(f"{directory}: found {len(cases)} cases, expected {summary['cases']}")
    return identity, cases


def score(record):
    outcomes = record["outcomes"]
    if not all(math.isfinite(o["distance"]) and math.isfinite(o["heading"]) for o in outcomes):
        raise ValueError("Non-finite physical outcome")
    selected = {}
    for metric, field in (("trajectory", "trajectory_costs"), ("endpoint", "costs")):
        costs = record[field]
        if not all(map(math.isfinite, costs)):
            raise ValueError(f"Non-finite {field}")
        selected[metric] = min(range(K), key=costs.__getitem__)
    best_distance = min(o["distance"] for o in outcomes)
    return {
        "any": any(o["reached"] for o in outcomes),
        "position_only": best_distance <= POSITION_RADIUS,
        "trajectory_selected": outcomes[selected["trajectory"]]["reached"],
        "endpoint_selected": outcomes[selected["endpoint"]]["reached"],
        "trajectory_selected_index": selected["trajectory"],
        "hits": sum(o["reached"] for o in outcomes),
        "min_distance": best_distance,
    }


def compare(baseline_directory, guided_directory):
    base_id, base = load_run(baseline_directory)
    guided_id, guided = load_run(guided_directory)
    for field in COMMON_IDENTITY:
        if base_id[field] != guided_id[field]:
            raise ValueError(f"Evaluation identity differs for {field}")
    if (base_id["temperature"] != guided_id["temperature"]
            and base_id.get("repulsion_strength", 0) != guided_id.get("repulsion_strength", 0)):
        raise ValueError("Both temperature and repulsion differ in this paired comparison")
    if base.keys() != guided.keys():
        raise ValueError("The sets of starts differ")
    rows = []
    for level, session, start in sorted(base):
        ref = base[level, session, start]
        new = guided[level, session, start]
        if ref["segment"] != new["segment"] or ref["controls"] != new["controls"]:
            raise ValueError(f"Replay segment or human/no-op controls differ at {level}/{session}/{start}")
        if ref["commands"][0] != new["commands"][0] or ref["outcomes"][0] != new["outcomes"][0]:
            raise ValueError(f"The deterministic candidate differs at {level}/{session}/{start}")
        rows.append({
            "case": {"map": level, "session": session, "start": start},
            "baseline": score(ref),
            "guided": score(new),
            "changed_commands": sum(a != b for a, b in zip(ref["commands"], new["commands"], strict=True)),
        })
    totals = {
        arm: {metric: sum(row[arm][metric] for row in rows) for metric in (*METRICS, "hits")}
        for arm in ("baseline", "guided")
    }
    paired = {}
    for metric in METRICS:
        gained = [r["case"] for r in rows if r["guided"][metric] and not r["baseline"][metric]]
        lost = [r["case"] for r in rows if r["baseline"][metric] and not r["guided"][metric]]
        paired[metric] = {
            "gained": len(gained), "lost": len(lost),
            "gained_cases": gained, "lost_cases": lost,
        }
    return {
        "split": "heldout", "cases": len(rows), "candidates": K, "position_radius": POSITION_RADIUS,
        "identity": {"baseline": base_id, "guided": guided_id},
        "totals": totals, "paired": paired, "trials": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("guided", type=Path)
    parser.add_argument("--output", type=Path, help="Defaults to paired_comparison.json in the guided directory")
    args = parser.parse_args()
    result = compare(args.baseline, args.guided)
    write(args.output or args.guided / "paired_comparison.json", result)
    print(json.dumps({"totals": result["totals"], "paired": result["paired"]}, indent=2))
