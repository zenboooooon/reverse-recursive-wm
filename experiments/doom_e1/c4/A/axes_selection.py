"""Rank the exact same C4 paths before seeing any replay labels."""
import torch
from torch.nn import functional as F
from axes_c4 import normalize
from axes_shared_wm import SharedWM


def rank(x):
    ordered = x.sort().values
    return (torch.searchsorted(ordered, x) + torch.searchsorted(ordered, x, right=True) - 1) * .5


def scores_for(encoder, paths, commands, mse):
    if getattr(encoder,'time_ranking',False):
        from axes_temporal_rank import temporal_rank
        time=temporal_rank(paths,goal_only=True)[0]
    else:
        diff = (paths[:, 1:10, :128] - paths[:, 10:, :128]).abs()
        logits = encoder.time(F.pad(diff, (0, 384)))
        labels = torch.arange(8, -1, -1, device=paths.device).expand(len(paths), -1)
        time = F.cross_entropy(logits.transpose(1, 2), labels, reduction='none').mean(1)
    d = paths[..., 160:]
    if getattr(encoder,'gru_only',False):
        endpoint=encoder.long_gru(d[:,0],normalize(commands))[1][:,1]
        return torch.stack((mse,time,(endpoint-d[:,-1]).square().mean(1)),-1)
    prediction = encoder.advance(d[:, :-1], normalize(commands))
    dynamics = (prediction - d[:, 1:]).square().mean((1, 2))
    return torch.stack((mse, time, dynamics), -1)


@torch.inference_mode()
def select(model, start, goal, candidates=4096, temperature=1., rng=None, chunk=256, uv_weights=None):
    if start.shape != (1,512) or goal.shape != start.shape or min(candidates,chunk)<1:
        raise ValueError('Expected one pair and positive search sizes')
    if getattr(model,"action_only",False):
        commands = []
        for offset in range(0,candidates,chunk):
            n = min(chunk,candidates-offset)
            commands.append(model.sample(start.expand(n,-1),goal.expand(n,-1),temperature,rng)[1])
        commands = torch.cat(commands)
        pred = model.encoder.long_gru(start[:,256:].expand(candidates,-1),normalize(commands))[1][:,1]
        score = (pred-goal[:,256:]).square().mean(1)
        assert torch.isfinite(score).all()
        return commands, {"dynamics":score}, {"dynamics":int(score.argmin())}
    if getattr(model,'ta_only',False):
        from axes_temporal_rank import temporal_rank
        cmds,values=[],[]
        for offset in range(0,candidates,chunk):
            n=min(chunk,candidates-offset)
            a=start.expand(n,-1)
            path,cmd=model.sample(a,goal.expand(n,-1),temperature,rng)
            time=temporal_rank(path,goal_only=True,width=384)[0]
            forward=model.tgru(a.contiguous(),normalize(cmd))
            mid=(forward[:,:9]-path[:,1:10,:384]).square().mean(2).mean(1)
            cmds.append(cmd)
            values.append(torch.stack((time,mid),1))
        scores=dict(zip(('time','t_mid'),torch.cat(values).T.contiguous()))
        assert all(torch.isfinite(v).all() for v in scores.values())
        return torch.cat(cmds),scores,{k:int(v.argmin()) for k,v in scores.items()}
    shared = isinstance(model, SharedWM)
    batches, extra, transitions = [], [], []
    time_errors=[]
    for offset in range(0,candidates,chunk):
        n = min(chunk,candidates-offset)
        a, b = start.expand(n,-1), goal.expand(n,-1)
        if shared:
            path, _, left, right = model.bridge.paired(a,b,temperature,rng)
            mse = (left-right).square().mean(-1)
            cmd = model.decode(path)[0].long()
        else:
            path, cmd = model.sample(a,b,temperature,rng)
            mse = (path[:, 1] - path[:, 0]).square().mean(-1)
        if uv_weights is not None:
            from axes_uv_select import temporal
            extra.append(temporal(path))
        if hasattr(model,'tgru'):
            forward=model.tgru(a.contiguous(),normalize(cmd))
            err=(forward-path[:,1:,:128]).square().mean(2)
            time_errors.append(torch.stack([err[:,:9].mean(1),err[:,9],err.mean(1),goal_t_mse(path)],1))
        if hasattr(model,'local_head'):
            d=path[...,160:]
            transitions.append(model.local_head(torch.cat([d[:,:-1],normalize(cmd),d[:,1:]],-1)).squeeze(-1))
        batches.append((cmd,scores_for(model.encoder,path,cmd,mse)))
    commands, values = map(torch.cat, zip(*batches))
    if not torch.isfinite(values).all():
        raise FloatingPointError('Nonfinite path scores')
    mse, time, dyn = values.contiguous().T.contiguous()
    scores = dict(mse=mse, time=time, dynamics=dyn, combined=(rank(time)+rank(dyn))*.5)
    if getattr(model.encoder,'gru_only',False):
        scores.pop('mse')
    if uv_weights is not None:
        from axes_uv_select import extend
        extend(scores,extra,uv_weights)
    if time_errors:
        errors=torch.cat(time_errors)
        assert torch.isfinite(errors).all()
        scores.update(zip(('t_mid','t_end','t_all','t_goal'),errors.T.contiguous()))
    if transitions:
        t=torch.cat(transitions)
        assert torch.isfinite(t).all() and t.shape==(candidates,10)
        scores.update(mean=-t.mean(1),minimum=-t.min(1).values,low3=-t.topk(3,largest=False).values.mean(1))
    picks = {key:int(v.argmin()) for key,v in scores.items()}
    return commands, scores, picks


def goal_t_mse(path):
    """Mean distance to the supplied goal over the nine generated T states."""
    if path.ndim != 3 or path.shape[1:] != (11,416):
        raise ValueError('Expected compact C4 paths [N,11,416]')
    return (path[:,1:10,:128].float()-path[:,10:,:128].float()).square().mean((1,2))
