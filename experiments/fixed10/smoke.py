"""Load the published policy and generate a fixed-ten plan on CPU without a dataset."""
import argparse
from pathlib import Path
import torch
from e1_fixed10 import make_policy

if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("e1_best", "transformer", "overlap-transformer",
                        "start-reconstruction-transformer"), default="e1_best")
    model_name = parser.parse_args().model
    sensors = model_name != "e1_best"
    ck = torch.load(Path(__file__).parent / "weights" / (model_name + ".pt"), map_location="cpu", weights_only=True)
    model = make_policy(ck["vocab"], sensors=sensors, generator_type=ck.get("generator_type", "transformer")).eval()
    model.load_state_dict(ck["model"], strict=True)
    shape = (5, 192, 192) if sensors else (3, 96, 96)
    rgb = torch.zeros(1, 14, *shape, dtype=torch.uint8)
    actions = torch.zeros(1,14,4,4,dtype=torch.int32)
    commands, costs = model.propose(rgb,actions,torch.Generator().manual_seed(17))
    assert commands.shape == (8,10,4,4) and costs.shape == (8,) and costs.isfinite().all()
    print(f"step={ck['step']} commands={tuple(commands.shape)} selected={int(costs.argmin())}")
