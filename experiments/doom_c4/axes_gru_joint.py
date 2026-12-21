"""Add long-range GRU supervision to the gradient-isolated reverse C experiment."""
import torch
from torch.nn import functional as F
from axes_c4 import normalize
from axes_gru import Dynamics,objective

def branch_targets(e,starts,ends,commands):
    n,k=ends.shape[:2]
    with torch.set_grad_enabled(getattr(e,'branch_encoder',False)), torch.autocast('cuda',torch.bfloat16,enabled=starts.is_cuda):
        # Reuse observed frame patches for overlapping windows.
        va=e.visual(starts.flatten(0,1)).reshape(n,4,256,512)
        vb=e.visual(ends.flatten(0,2)).reshape(n,k,5,256,512)
        v=torch.cat([va[:,None].expand(-1,k,-1,-1,-1),vb],2).flatten(0,1)
        ix=torch.tensor([0,5],device=v.device)[:,None]+torch.arange(4,device=v.device)
        z=e.fuse(v[:,ix].flatten(0,1),normalize(commands.flatten(0,1))[:,ix].flatten(0,1))[0]
    return z[:,256:].reshape(n,k,2,256).float(),normalize(commands[:,:,4:])

def real_loss(e,z,actions,batch):
    b,c=branch_targets(e,*batch) if batch is not None else (None,None)
    d=z[:,:,256:].float()
    # Targets and negative labels are not trained to move toward predictions.
    real=torch.cat([d[:,:1],d[:,1:].detach()],1)
    return objective(e.long_gru,real,normalize(actions[:,4:]),b,c)

def replace_dynamics(e, *, no_dyn_history=False):
    if no_dyn_history:
        e.dyn_history=None
    del e.dyn
    e.gru_only=True
    e.residual=False
    e.long_gru=Dynamics()

def generated_loss(e,d,cmd,isolate=True):
    if not isolate:
        _,p=e.long_gru(d[:,0],cmd)
        return .5*F.mse_loss(p[:,0],d[:,5])+F.mse_loss(p[:,1],d[:,10])
    params={k:v.detach() for k,v in e.long_gru.named_parameters()}
    _,p=torch.func.functional_call(e.long_gru,params,(d[:,0].detach(),cmd))
    return .5*F.mse_loss(p[:,0],d[:,5])+F.mse_loss(p[:,1],d[:,10])
