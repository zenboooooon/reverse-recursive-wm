"""Measure direct decoding and shifted overlap on dev windows at the selected checkpoint."""
import json
import argparse
from pathlib import Path

import os
import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader

from e1_fixed10 import SENSOR_OUT, Windows, make_policy
from e1_fixed10_sensors import sample_window
from runtime import write


def decode(model, states):
    return torch.stack([getattr(model, f"values{i}")[field.argmax(-1)]
                        for i, field in enumerate(model.history_fields(states))], dim=-1)


def block_accuracy(predicted, actual):
    # Exact native commands: four fields on each of four tics.
    return (predicted == actual).flatten(-2).all(-1).float().mean().item()


@torch.inference_mode()
def evaluate(out):
    torch.set_num_threads(3)
    ck=torch.load(out/"policy.pt",map_location="cpu",weights_only=True)
    model=make_policy(ck["vocab"],sensors=True,generator_type=ck["generator_type"]).eval()
    model.load_state_dict(ck["model"])
    rows=[r for r in json.loads((out/"manifest.json").read_text()) if r["split"]=="dev"]
    # Stateless windows independent of the seed-18 dev batches used for model selection.
    data=Windows(rows,0,256,617,sample_window)
    generator=torch.Generator().manual_seed(617)
    batches=[]
    for images,actions in DataLoader(data,batch_size=4,num_workers=2):
        z,g=model.encode(images,actions)
        target=model.history_targets(actions)
        teacher=decode(model,z)
        stats=dict(teacher_history=block_accuracy(teacher[:,1:],target[:,1:]),
                   teacher_latest=block_accuracy(teacher[:,1:,-1],actions[:,4:]),
                   teacher_terminal=block_accuracy(teacher[:,-1,-1],actions[:,-1]),
                   repeat_start=block_accuracy(actions[:,3:4].expand_as(actions[:,4:]),actions[:,4:]))
        is_transformer = ck["generator_type"] in ("overlap-transformer", "start-reconstruction-transformer")
        if is_transformer:
            mean, logvar = model.gaussian(model.prior(torch.cat((z[:,0], g), dim=-1)))
            sample_code = mean + torch.randn(mean.shape, generator=generator) * (0.5 * logvar).exp()
            # z10 is the masked goal condition, so only evaluate readouts through z9.
            paths = [(label, model.bridge(z[:,0], g, code, 10)[:, :-1])
                     for label, code in (("center", mean), ("sample", sample_code))]
        else:
            paths = [(label, model.diffusion_path(z[:,0],g,noise)) for label,noise in
                     (("center",torch.zeros_like(z[:,1:])),("sample",torch.randn(z[:,1:].shape,generator=generator)))]
        for group,path in paths:
            if ck["generator_type"] == "start-reconstruction-transformer":
                stats[group+"_start_mse"] = model.start_reconstruction_error(path[:,1:], z[:,0]).mean().item()
                stats[group+"_repeat_z1_mse"] = (path[:,1]-z[:,0]).square().mean().item()
            pred=decode(model,path)
            stats[group+"_overlap"]=block_accuracy(pred[:,:-1,1:],pred[:,1:,:-1])
            count=pred.shape[1]
            stats[group+"_latest"]=block_accuracy(pred[:,1:,-1],target[:,1:count,-1])
            if is_transformer:
                stats[group+"_generated_pair_overlap"]=block_accuracy(pred[:,1:-1,1:],pred[:,2:,:-1])
                shared_match = pred[:,1:-1,1:] == pred[:,2:,:-1]
                stats[group+"_all_three_shared"]=shared_match.flatten(2).all(-1).float().mean().item()
                stats[group+"_generated_shared_correct"]=block_accuracy(pred[:,2:,:-1],target[:,2:count,:-1])
            else:
                stats[group+"_terminal"]=block_accuracy(pred[:,-1,-1],actions[:,-1])
        batches.append(stats)
    metrics={k:float(np.mean([v[k] for v in batches])) for k in batches[0]}
    report=dict(checkpoint_step=ck["step"],windows=len(data),seed=617,
                unit="4 tics x 4 fields exact match",metrics=metrics)
    if ck["generator_type"] == "start-reconstruction-transformer":
        report["mse_unit"]="mean squared difference per latent dimension"
    write(out/"history_readout_dev.json",report)
    client=mlflow.MlflowClient(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    run=json.loads((out/"mlflow.json").read_text())["run_id"]
    for name,value in metrics.items():
        prefix="dev_" if name.endswith("_mse") else "dev_block_exact_"
        client.log_metric(run,prefix+name,value,step=ck["step"])
    print(ck["step"],metrics,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=("history","overlap-transformer","start-reconstruction-transformer"),default="history")
    args=parser.parse_args()
    suffix="_history_diffusion" if args.model=="history" else "_"+args.model.replace("-","_")
    evaluate(SENSOR_OUT.with_name(SENSOR_OUT.name+suffix))
