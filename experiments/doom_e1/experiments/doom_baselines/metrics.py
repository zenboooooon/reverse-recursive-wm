"""Offline diagnostics, called only after selecting and freezing the plan."""
import torch
from torch import Tensor
from torch.nn import functional as F

from .common import Batch, Inputs


def _accuracy(costs: Tensor, targets: Tensor) -> float:
    """Expected top-1 accuracy under uniform random resolution of exact ties."""
    if not torch.isfinite(costs).all():
        raise ValueError("Non-finite action score")
    winners = costs == costs.amin(dim=1, keepdim=True)
    correct = winners.gather(1, targets[:, None]).squeeze(1)
    return (correct.float() / winners.sum(dim=1)).mean().item()


def _reconstruction(selected: Tensor, recorded: Tensor) -> dict[str, float | None]:
    # Keep the full recorded turn precision, even for longtic source demos.
    pred = selected.float().unflatten(-1, (4, 9))
    truth = recorded.float().unflatten(-1, (4, 9))
    delta = pred - truth
    move = delta[..., :2].abs().mean() * 127
    degrees = (delta[..., 2] * 180 + 180).remainder(360) - 180
    pressed = pred[..., 3:] >= 0.5
    expected = truth[..., 3:] >= 0.5
    tp = (pressed & expected).sum().item()
    npred, ntrue = pressed.sum().item(), expected.sum().item()
    return {
        "move_mae": move.item(),
        "turn_mae_deg": degrees.abs().mean().item(),
        "button_accuracy": (pressed == expected).float().mean().item(),
        "button_precision": tp / npred if npred else None,
        "button_recall": tp / ntrue if ntrue else None,
    }


@torch.no_grad()
def diagnostics(model, batch: Batch, selected: Tensor, negatives: Tensor) -> dict[str, float | None]:
    """Evaluate a frozen model on already selected [B,H,36] legal plans.

    Supply four held-out negative sequences from other trajectories per start.
    ACC3 uses the first two negatives. ACC5 uses all four. Button metrics pool
    all six command bits and all tics in this batch. Movement MAE averages
    forward and sideways errors in native command units. Turn MAE is circular.
    """
    b, h, width = batch.actions.shape
    if not b or h not in (5, 10) or width != 36 or batch.future.shape[:2] != (b, h):
        raise ValueError("Expected a nonempty batch of five or ten aligned decisions")
    if selected.shape != batch.actions.shape or negatives.shape != (b, 4, h, width):
        raise ValueError("Expected one selected plan and four negatives per example")
    candidates = torch.cat((batch.actions[:, None], negatives), dim=1)
    scores = model.score(batch.inputs, candidates)
    if scores.shape != (b, 5):
        raise ValueError("Expected one score per complete plan")
    positive = torch.zeros(b, dtype=torch.long, device=scores.device)
    result = {f"acc{k}": _accuracy(scores[:, :k], positive) for k in (3, 5)}
    result.update(_reconstruction(selected, batch.actions))

    # Hide even the terminal image during the sensitivity probe. Encode the
    # two reference observations separately only after both rollouts finish.
    x = batch.inputs
    blind = Inputs(x.frames, x.past, torch.zeros_like(x.goal))
    commands = torch.stack((batch.actions, torch.zeros_like(batch.actions)), dim=1)
    predicted = model.rollout(blind, commands)[:, :, 4::5]
    observed = model.encoder(batch.future[:, 4::5])
    # For spatial JEPA compare the complete grid, keeping token order.
    cosine = F.cosine_similarity(predicted.float().flatten(3), observed.float().flatten(2)[:, None], dim=-1)
    recorded, noop = cosine.mean(dim=0)
    for j, step in enumerate(range(5, h + 1, 5)):
        result[f"cos_recorded_{step}"] = recorded[j].item()
        result[f"cos_noop_{step}"] = noop[j].item()
        result[f"cos_gap_{step}"] = (recorded[j] - noop[j]).item()
    return result


@torch.no_grad()
def branch_accuracy(model, batch: Batch) -> float:
    """ACC8 from independent held-out branches grouped by start, eight rows each.

    Every branch's goal competes against all eight action sequences of its own
    start. The caller is responsible for excluding training origins.
    """
    b, h, width = batch.actions.shape
    if not b or b % 8 or h not in (5, 10) or width != 36:
        raise ValueError("Expected complete groups of eight branches")
    for history in (batch.inputs.frames, batch.inputs.past):
        group = history.unflatten(0, (-1, 8))
        if not torch.equal(group, group[:, :1].expand_as(group)):
            raise ValueError("Branch histories differ within an origin")
    candidates = batch.actions.unflatten(0, (-1, 8)).repeat_interleave(8, dim=0)
    scores = model.score(batch.inputs, candidates)
    if scores.shape != (b, 8):
        raise ValueError("Expected one score per branch")
    return _accuracy(scores, torch.arange(b, device=scores.device) % 8)
