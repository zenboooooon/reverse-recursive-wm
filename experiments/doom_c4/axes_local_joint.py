"""One-step contrastive scoring, trained jointly on real sequences and branch frames."""
from axes_c4 import normalize,torch,F

def auxiliary(e,net,z,actions,batch):
    d=z[:,:,256:].float()
    a=normalize(actions[:,4:])
    x,y=d[:,:-1],d[:,1:]
    real=torch.cat([x,a,y],-1).flatten(0,1)
    ix=torch.arange(1,11,device=d.device)
    # A nonzero temporal offset, including the possible start frame.
    j=(ix+torch.randint(1,11,ix.shape,device=d.device))%11
    pairs=[]
    for cmd,dest in [(a.roll(1,0),y),(a,d[:,j]),(a,y.roll(1,0))]:
        pairs.append((real,torch.cat([x,cmd,dest],-1).flatten(0,1)))
    if batch is not None:
        starts,ends,commands=batch
        n,k=ends.shape[:2]
        with torch.autocast('cuda',torch.bfloat16,enabled=starts.is_cuda):
            v=e.visual(starts.flatten(0,1)).reshape(n,4,256,512)
            last=e.visual(ends[:,:,0].flatten(0,1)).reshape(n,k,256,512)
            h=normalize(commands[:,:,:5])
            before=e.fuse(v,h[:,0,:4])[0][:,256:]
            def after(t):
                frames=torch.cat([v[:,None,1:].expand(-1,k,-1,-1,-1),t[:,:,None]],2)
                return e.fuse(frames.flatten(0,1),h[:,:,1:].flatten(0,1))[0][:,256:]
            prefix=torch.cat([before[:,None].expand(-1,k,-1),h[:,:,4]],2).flatten(0,1)
            pairs.append(tuple(torch.cat([prefix,after(t)],1) for t in (last,last.roll(1,1))))
    losses=[];wins=[]
    for pos,neg in pairs:
        valid=(pos!=neg).any(1)
        good,bad=net(torch.cat([pos,neg])).flatten().chunk(2)
        def avg(t):return (t*valid).sum()/valid.sum().clamp_min(1)
        losses.append(avg(F.softplus(bad-good)+.25*(F.softplus(-good)+F.softplus(bad))))
        wins.append(avg((good>bad).float()))
    return torch.stack(losses).mean(),torch.stack(wins)

def generated_local_loss(model,z,replay):
    from axes_reverse_wm import fixed_forward
    # Replay the same sampled path without a gradient route into its endpoints.
    path,_=model.bridge(z[:,0].detach(),z[:,10].detach(),rng=replay)
    commands,_=model.decode(path,straight_through=True,freeze_readout=True)
    d=path[...,160:]
    inputs=torch.cat((d[:,:-1],normalize(commands),d[:,1:]),-1)
    scores=fixed_forward(model.local_head,inputs)
    return F.softplus(-scores).mean(),scores.mean()
