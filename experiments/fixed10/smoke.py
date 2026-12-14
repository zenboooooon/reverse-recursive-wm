"""Load the published policy and generate a fixed-ten plan on CPU without a dataset."""
from pathlib import Path
import torch
from e1_fixed10 import HumanWM

if __name__ == "__main__":
    torch.set_num_threads(2)
    ck = torch.load(Path(__file__).parent/"weights/e1_best.pt", map_location="cpu", weights_only=True)
    model = HumanWM(ck["vocab"]).eval()
    model.load_state_dict(ck["model"], strict=True)
    rgb = torch.zeros(1,14,3,96,96,dtype=torch.uint8)
    actions = torch.zeros(1,14,4,4,dtype=torch.int32)
    commands, costs = model.propose(rgb,actions,torch.Generator().manual_seed(17))
    assert commands.shape == (8,10,4,4) and costs.shape == (8,) and costs.isfinite().all()
    print(f"step={ck['step']} commands={tuple(commands.shape)} selected={int(costs.argmin())}")
