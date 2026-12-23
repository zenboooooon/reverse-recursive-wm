"""Read-only integration checks with random weights, a real UV window and one dev prefix."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import Config, MODELS, propose, replay
from .train import microbatches
from .data import BranchData, UVData, make_batch
from .profiles import config_for, frozen_reference, make_model
from .sites import sites


@torch.no_grad()
def run(root, probe, dim, extra_bank, *, profile, vjepa_weights, methods):
    cfg = Config()
    uv = UVData(root, cfg, extra_bank)
    f, a = uv[0]
    batch = make_batch(f[None], a[None], "cpu")
    branches = BranchData(uv).sample(17, 0, 1, "cpu")
    print(f"train segments {len(uv.train)}, schedule {len(uv)}, "
          f"dev {len(sites(uv, 'dev'))}, debug {len(sites(uv, 'debug90'))}", flush=True)
    for name in methods:
        cfg = config_for(name, profile, dim=dim)
        torch.manual_seed(17)
        model = make_model(name, cfg, vjepa_weights=vjepa_weights).eval()
        if name == "lewam" and profile == "paper":
            model.fit_action_stats(uv)
        print(name, profile, "trainable", sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
        branch = next(microbatches(branches, 1)) if name == "injepa" and profile == "paper" else branches
        for example in (batch, branch):
            values = model.loss(example)
            if not all(v.ndim == 0 and torch.isfinite(v) for v in values.values()):
                raise ValueError(f"{name} produced invalid losses")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            spec = dict(format=1, model=name, config=asdict(cfg), seed=17, data=uv.identity, **frozen_reference(name, cfg))
            checkpoint = folder / "init.pt"
            torch.save(dict(spec=spec, step=0, model=model.state_dict()), checkpoint)
            del model
            plans = folder / "plans"
            propose.run(argparse.Namespace(
                doom_root=root, extra_bank=extra_bank, device="cpu", checkpoint=checkpoint, out=plans,
                split="dev", limit=1, candidates=2, seed=17, warmup=0, swap=False,
                refine_steps=None, feedback=None, budget_ms=None, vjepa_weights=vjepa_weights,
                performance_only=False))
            if probe:
                output = folder / "replay"
                replay.run(argparse.Namespace(
                    doom_root=root, probe=probe, plans=plans, out=output, selected_only=False))
                result = json.loads((output / "summary.json").read_text())
                if result["count"] != 1 or result["excluded"]:
                    raise ValueError("Unexpected reference exclusion")
            print(f"{name} passed (untrained WM, no parameter updates)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doom-root", type=Path, required=True)
    parser.add_argument("--extra-bank", type=Path)
    parser.add_argument("--probe", type=Path, help="Enable real replay via the DSDA gameplay-trace probe")
    parser.add_argument("--dim", type=int, help="Override the width in common mode")
    parser.add_argument("--profile", choices=("common", "paper"), default="paper")
    parser.add_argument("--vjepa-weights", type=Path)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    args = parser.parse_args()
    run(args.doom_root, args.probe, args.dim, args.extra_bank, profile=args.profile,
        vjepa_weights=args.vjepa_weights, methods=args.models)
