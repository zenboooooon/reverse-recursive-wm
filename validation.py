"""Fixed validation samples for selecting the action policy."""
import torch

from train import goal_endpoints, inverse_loss, latent_cache, policy_features


@torch.no_grad()
def validate(model, head, train, dev, refs, cfg, device, stage="direct_bc"):
    model.eval()
    head.eval()
    cache = latent_cache(model, dev, device)
    ref_cache = {i: latent_cache(model, [train[i]], device)[0] for _, i in refs.values()}
    samples = [(i, t, t + cfg.goal_steps) for i, ep in enumerate(dev) for t in range(len(ep.actions)-7)]
    goals = goal_endpoints(dev, samples, refs, None, cfg.goal_steps)
    current = torch.stack([cache[i][t] for i,t,_ in samples])
    goal = torch.stack([ref_cache[refs[dev[i].description["track"]][1]][t] for _,i,t in goals])
    truth = torch.stack([dev[i].actions[t] for i,t,_ in samples]).to(device)
    return inverse_loss(head(policy_features(model, current, goal, stage)), truth).item()
