import json
import math
import os
import time
from pathlib import Path

import cv2
import mlflow
import torch
from torch.nn import functional as F

from axes_block4 import BlockWM
from axes_cb import save
from axes_dino import SHA
from axes_dino_swaps import ScreenSwaps
from axes_tps_data import batches, dev
from axes_tps_render import ENGINE, B
from e1_fixed10 import normalize
from map01_latent_queue import exclusive, write
from render_dsda_human_multimap import digest

ROOT = B / "a64"
N = 20000


@torch.inference_mode()
def validate(m, held):
    m.eval()
    rng = torch.Generator(device="cuda").manual_seed(17)
    rows = []
    for i in range(0, 512, 32):
        f = torch.from_numpy(held[0][i : i + 32].copy()).cuda()
        a = held[1][i : i + 32]
        with torch.autocast("cuda", torch.bfloat16):
            z, _ = m.encode(f, a)
        _, r = m.objective(z, a, rng)
        fw = m.tgru(z[:, 0], normalize(a[:, 4:]))
        r["tgru_mse"] = F.mse_loss(fw, z[:, 1:, :128])
        rows.append(r)
    return {"val_" + k: float(torch.stack([r[k] for r in rows]).mean()) for k in rows[0]}


def train(slot=64, depth=1):
    suffix = f"-L{depth}" if depth != 1 else ""
    root = ROOT
    if (root / "done.json").exists():
        return
    cfg = dict(
        slot=slot,
        action_width=4 * slot,
        latent_width=384 + 4 * slot,
        steps=N,
        seed=17,
        horizon=20,
        block=4,
        stages="16,12,8,4",
        rgb_only=True,
        dino_frozen=True,
        dino_rgb=SHA,
        no_dyn_history=True,
        screen_swaps=True,
        batch=32,
        lr=0.0001,
        overlap_weight=0.0,
        real_aux_windows="0-10,10-20",
        gru_endpoints="8,20",
        local_stride=4,
        local_weight=0.2,
        generated_local_weight=0.2,
        wm_time_weight=0.0,
        data="UV human + local swap only",
    )
    cfg.update(metadata())
    suffix += "-TPS"
    torch.manual_seed(17)
    if depth != 1:
        cfg["wm_layers"] = depth
    m = BlockWM(slot, depth)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"])
    path = root / "resume.pt"
    start = 0
    rid = None
    best = float("inf")
    best_step = 0
    for file in (path, root / "previous.pt"):
        if not file.exists():
            continue
        try:
            ck = torch.load(file, map_location="cpu", weights_only=True)
        except Exception:
            if file == path and (root / "previous.pt").exists():
                file.rename(root / f"bad-{time.time_ns()}.pt")
                continue
            raise
        assert ck["config"] == cfg
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        torch.cuda.set_rng_state(ck["rng"])
        start, rid, best, best_step = [ck[k] for k in ("step", "run", "best", "best_step")]
        print("resumed", start, flush=True)
        del ck
        break
    held = dev(20)
    stream = batches(start, 20)
    swaps = ScreenSwaps()
    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI") or "sqlite:///" + str(Path("runs/mlflow.db").resolve())
    )
    mlflow.set_experiment("Doom-E1-human-play-fixed10")
    with mlflow.start_run(run_id=rid, run_name=f"RGB-DINO-block4-H20-A{4 * slot}{suffix}-s17") as run:
        rid = run.info.run_id
        mlflow.log_params(cfg)
        write(root / "config.json", dict(**cfg, run=rid))
        for i in range(start + 1, N + 1):
            if (B / "stop").exists():
                return
            m.train()
            f, a = next(stream)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                z, g = m.encode(f, a)

                def halves(x, n):
                    return torch.cat([x[:, :n], x[:, 10 : 10 + n]])

                aux, em = m.encoder.latent_objective(
                    halves(z, 11), halves(g, 11), halves(a, 14), overlap_weight=0.0
                )
            replay = torch.Generator(device="cuda").set_state(torch.cuda.get_rng_state())
            wm, metrics = m.objective(z, a)
            gen = m.gen_local(z, replay)
            if i == start + 1:
                grads = torch.autograd.grad(gen, params, allow_unused=True, retain_graph=True)
                bridge = set(m.bridge.parameters())
                assert all(g is None for p, g in zip(params, grads) if p not in bridge)
                assert sum(g.norm() for g in grads if g is not None) > 0
            local, win = m.local_real(z, a, swaps.sample(17, i, horizon=4))
            tg, dg = m.forward_real(z, a)
            loss = wm + aux + tg + dg + 0.2 * (local + gen)
            loss.backward()
            if i == start + 1:
                assert all(
                    layer.self_attn.in_proj_weight.grad.norm() > 0 for layer in m.bridge.reverse.prefix
                )
                assert not m.encoder.vit.dino.training and m.encoder.dyn_history is None
                assert all(
                    p.grad is None and not p.requires_grad for p in m.encoder.vit.dino.parameters()
                )
                assert all(
                    mod.weight.grad.norm() > 0
                    for mod in [
                        m.encoder.vit.project,
                        m.local_head[0],
                        m.encoder.readout[0],
                        m.tgru.init,
                    ]
                )
                print(
                    "Verified frozen backbone, generated local gradients WM only, dense",
                    z.shape,
                    "block",
                    z[:, ::4].shape,
                    flush=True,
                )
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            if i == 1 or i % 50 == 0:
                metrics.update(
                    total=loss,
                    local=local,
                    local_fork_win=win,
                    tgru=tg,
                    dgru=dg,
                    gen=gen,
                    hist=em["hist"],
                )
                values = {"train_" + k: float(v.detach()) for k, v in metrics.items()}
                if i == 1 or i % 250 == 0:
                    values.update(validate(m, held))
                    score = values["val_loss"]
                    assert math.isfinite(score)
                    state = dict(config=cfg, step=i, run=rid, model=m.state_dict())
                    if score < best:
                        best = score
                        best_step = i
                        save(dict(**state, metrics=values), root / "best.pt")
                    save(
                        dict(
                            **state,
                            best=best,
                            best_step=best_step,
                            opt=opt.state_dict(),
                            rng=torch.cuda.get_rng_state(),
                        ),
                        root / "next.pt",
                    )
                    if path.exists():
                        path.replace(root / "previous.pt")
                    (root / "next.pt").replace(path)
                    if i % 10000 == 0:
                        save(dict(**state, metrics=values), root / f"step{i}.pt")
                values.update(best=best, best_step=best_step)
                mlflow.log_metrics(values, i)
                write(
                    root / "progress.json",
                    dict(step=i, run=rid, pid=os.getpid(), stamp=time.time(), **values),
                )
                print(i, values, flush=True)
        write(root / "done.json", dict(step=N, run=rid, best=best, best_step=best_step))


def metadata():
    return dict(
        camera="TPS",
        schedule_sha256=json.loads((B / "windows.json").read_text())["plan_sha256"],
        renderer_sha256=digest(ENGINE),
        segments=2911,
    )


def validate_resume(root):
    for p in [root / "resume.pt", root / "previous.pt"]:
        if not p.exists():
            continue
        try:
            ck = torch.load(p, map_location="cpu", weights_only=True)
            assert 0 < ck["step"] <= 20000 and (ck["step"] == 1 or ck["step"] % 250 == 0)
            assert all(torch.isfinite(t).all() for t in ck["model"].values())
            assert len(ck["opt"]["state"]) and all(
                int(st["step"]) == ck["step"]
                and torch.isfinite(st["exp_avg"]).all()
                and torch.isfinite(st["exp_avg_sq"]).all()
                for st in ck["opt"]["state"].values()
            )
            assert ck["rng"].numel() > 0 and ck["run"]
        except Exception:
            if p.name == "resume.pt" and (root / "previous.pt").exists():
                p.rename(root / f"bad-{time.time_ns()}.pt")
                continue
            raise
        assert all(ck["config"][k] == v for k, v in metadata().items())
        print("Validated", p, ck["step"], flush=True)
        return
    if (root / "progress.json").exists():
        raise RuntimeError("Missing checkpoint for previous training")


def preflight():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU with bfloat16 support is required")
    assert (B / "ready.json").is_file(), "Run ./run.sh prepare first"
    assert json.loads((B / "ready.json").read_text()) == metadata()
    if digest(B / "schedule.npy") != metadata()["schedule_sha256"]:
        raise ValueError("Training window order changed")
    if not (B / "dev.npy").is_file() or not (B / "labels.npy").is_file():
        raise ValueError("Validation inputs missing. Run ./run.sh prepare")


def main():
    cv2.setNumThreads(1)
    ROOT.mkdir(exist_ok=True, parents=True)
    with exclusive(ROOT / "lock"):
        if (ROOT / "done.json").exists() or (B / "stop").exists():
            return
        preflight()
        while torch.cuda.mem_get_info()[0] < 14 * 1024**3:
            if (B / "stop").exists():
                return
            print("Waiting for 14 GiB available on GPU. Next check in 120s.", flush=True)
            time.sleep(120)
        validate_resume(ROOT)
        train()


if __name__ == "__main__":
    main()
