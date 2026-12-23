import torch
from torch import nn
import torch.nn.functional as F
import os,time,mlflow,hashlib
from axes_c4 import exclusive,write
N=20000
class Dynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.init=nn.Linear(256,256)
        self.gru=nn.GRUCell(272,256)
        self.direction=nn.Linear(256,256)
        self.endpoint=nn.Sequential(nn.Linear(256,384),nn.GELU(),nn.Linear(384,256),nn.LayerNorm(256))
    def forward(self,start,cmd):
        h=self.init(start)
        v=torch.zeros_like(h)
        vs=[];pred=[]
        for t,a in enumerate(cmd.unbind(1),1):
            h=self.gru(torch.cat([a,v],1),h)
            v=F.normalize(self.direction(h),dim=-1)
            vs.append(v)
            if t in (5,10):pred.append(self.endpoint(h))
        return torch.stack(vs,1),torch.stack(pred,1)
def direction(v,z):
    delta=z[:,1:]-z[:,:-1]
    w=(delta.norm(dim=-1)/.25).clamp_max(1)
    return ((1-(v*F.normalize(delta,dim=-1)).sum(-1))*w).mean()
def objective(m,z,a,b,c):
    # Negative actions are sampled independently at each step from other windows.
    n=len(z)
    ix=(torch.arange(n,device=z.device)[:,None]+torch.randint(1,n,(n,10),device=z.device))%n
    neg=a[ix,torch.arange(10,device=z.device)]
    v,p=m(z[:,0].repeat(2,1),torch.cat([a,neg]))
    good,bad=p.chunk(2)
    gt=z[:,5::5]
    err=(good-gt).square().mean(-1)
    alt=(bad-gt).square().mean(-1)
    rank=F.softplus((err[:,1]-alt[:,1])/.01).mean()
    direct=direction(v[:n],z)
    branch=err.new_zeros(())
    if b is not None:
        bv,bp=m(b[:,:,0].flatten(0,1),c.flatten(0,1))
        target=b[:,:,1 if b.size(2)==2 else 5]
        pred=bp[:,0].reshape_as(target)
        def center(x):return F.normalize(x-x.mean(1,keepdim=True),dim=-1)
        sim=center(pred)@center(target).transpose(1,2)/.1
        classification=F.cross_entropy(sim.flatten(0,1),torch.arange(8,device=z.device).repeat(len(b)))
        # Let only the discrimination term update the branch encoder.
        regression=pred
        if b.requires_grad:
            regression=m(b[:,:,0].detach().flatten(0,1),c.flatten(0,1))[1][:,0].reshape_as(target)
        branch=classification+F.mse_loss(regression,target.detach())
    five,ten=err.mean(0).unbind()
    loss=ten+.5*five+.1*direct+.1*rank+.2*branch
    return torch.stack([loss,five,ten,direct,rank,branch])
