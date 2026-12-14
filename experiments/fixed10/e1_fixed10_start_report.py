"""Pair gameplay outcomes across training objectives and evaluate start-MSE ranking within starts."""
import argparse
from pathlib import Path

import os
import mlflow
import numpy as np

from e1_fixed10_compare_sampling import K, load_run, score
from runtime import write


def compare(baseline_dir, reconstruction_dir):
    old_id, old = load_run(baseline_dir)
    new_id, new = load_run(reconstruction_dir)
    for field in ("seed", "temperature", "repulsion_strength", "goal_actions", "protocol"):
        if old_id.get(field) != new_id.get(field):
            raise ValueError(f"Unpaired sampling configuration for {field}")
    if old.keys() != new.keys():
        raise ValueError("Different replay starts")
    rows = []
    for key in sorted(old):
        previous, current = old[key], new[key]
        if any(previous[f] != current[f] for f in ("segment", "controls")):
            raise ValueError(f"Different replay segment or control outcomes at {key}")
        before, after = score(previous), score(current)
        before["center_reached"] = previous["outcomes"][0]["reached"]
        after["center_reached"] = current["outcomes"][0]["reached"]
        hits = np.array([o["reached"] for o in current["outcomes"]], dtype=bool)
        costs = np.asarray(current["start_reconstruction_costs"])
        if costs.shape != (K,) or not np.isfinite(costs).all():
            raise ValueError(f"Missing or non-finite scores at {key}")
        order = np.argsort(costs, kind="stable")
        auc = None
        if hits.any() and not hits.all():
            # Probability that a successful candidate ranks above a failed one, half credit for ties.
            good, bad = costs[hits, None], costs[~hits]
            auc = float((good < bad).mean() + 0.5 * (good == bad).mean())
        rows.append(dict(case=key, baseline=before, reconstruction=after,
                         start_selected=bool(hits[order[0]]), start_selected_index=int(order[0]), start_auc=auc,
                         quartile_hits=[int(hits[q].sum()) for q in np.split(order, 4)]))
    totals = {arm: {metric: sum(r[arm][metric] for r in rows) for metric in
                   ("any", "hits", "trajectory_selected", "endpoint_selected", "position_only", "center_reached")}
              for arm in ("baseline", "reconstruction")}
    totals["reconstruction"]["start_selected"] = sum(r["start_selected"] for r in rows)
    centers = [r for r in rows if r["start_selected_index"] == 0]
    totals["reconstruction"]["start_picked_center"] = len(centers)
    totals["reconstruction"]["start_picked_center_reached"] = sum(r["start_selected"] for r in centers)
    gained = [r["case"] for r in rows if r["reconstruction"]["any"] and not r["baseline"]["any"]]
    lost = [r["case"] for r in rows if r["baseline"]["any"] and not r["reconstruction"]["any"]]
    aucs = [r["start_auc"] for r in rows if r["start_auc"] is not None]
    return dict(identity=dict(baseline=old_id, reconstruction=new_id), cases=len(rows), candidates=K,
                totals=totals, gained=gained, lost=lost, mixed_outcome_cases=len(aucs),
                macro_start_auc=float(np.mean(aucs)) if aucs else None,
                quartile_hits=np.sum([r["quartile_hits"] for r in rows], axis=0).tolist(),
                candidates_per_quartile=len(rows)*K//4, trials=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("reconstruction", type=Path)
    args=parser.parse_args()
    result=compare(args.baseline, args.reconstruction)
    path=args.reconstruction/"paired_start_reconstruction.json"
    write(path, result)
    identity=result["identity"]["reconstruction"]
    client=mlflow.MlflowClient(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    if result["macro_start_auc"] is not None:
        client.log_metric(identity["run_id"], "heldout_start_mse_macro_auc", result["macro_start_auc"], step=identity["checkpoint_step"])
    client.set_tag(identity["run_id"], "paired_start_reconstruction_report", str(path.resolve()))
    print({k:result[k] for k in ("totals","mixed_outcome_cases","macro_start_auc","quartile_hits")})
