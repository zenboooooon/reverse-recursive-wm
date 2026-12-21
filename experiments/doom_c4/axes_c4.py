"""E1 C4 model components for the selected variant, without the local dataset loader."""
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from model import encoder as ENC

def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))

def normalize(a):
    return (a.float()/a.new_tensor([50,50,8192,255]).float()).flatten(-2)


class C(nn.Module):
    def __init__(self,kind,values):
        super().__init__()
        self.kind=kind
        cfg=ENC.ModelConfig(image_size=192,channels=5,patch_size=12,width=512,spatial_layers=2,temporal_layers=2,history_actions=0)
        self.vit=ENC.SpatialViT(cfg)
        vs=values
        self.sizes=[len(v) for v in vs]
        for i,v in enumerate(vs):self.register_buffer('v'+str(i),torch.tensor(v))
        self.register_buffer('mask',torch.block_diag(*[torch.ones(1,n) for n in (128,128,256)]))
        self.time=mlp(512,256,10)
        self.idm=mlp(1536,384,4*sum(self.sizes))
        self.dyn=mlp(528,384,512)
        if kind=='C':
            self.q=nn.Parameter(torch.randn(1,3,512)*.02)
            self.pos=nn.Parameter(torch.randn(1,4,1,512)*.02)
            self.cross=nn.MultiheadAttention(512,4,batch_first=True)
            self.action=mlp(64,128,1024)
            self.out=nn.ModuleList([mlp(512,512,n) for n in [128,128,256]])

    def visual(self,f):
        v=self.vit
        p=v.patch_embed(f.float()/255).flatten(2).transpose(1,2)
        x=torch.cat((v.cls.expand(len(f),-1,-1),p),1)+v.position
        return v.output_norm(v.blocks(x)[:,1:])
    def encode(self,f,a,attention=False):
        ix=torch.arange(11,device=a.device)[:,None]+torch.arange(4,device=a.device)
        v=self.visual(f.flatten(0,1)).unflatten(0,(len(f),14))
        z,g=self.fuse(v[:,ix].flatten(0,1),normalize(a)[:,ix].flatten(0,1),attention)
        return z.reshape(-1,11,512),g.reshape(-1,11,512)
class Model(C):
    def __init__(self,kind,values=None):
        assert kind=='C4'
        super().__init__('C',values)
        self.kind=kind
        self.q=nn.Parameter(torch.randn(1,6,512)*.02)
        self.action=nn.Linear(16,512)
        self.dyn_history=mlp(64,128,512)
        self.out[1]=mlp(512,256,32)
        self.readout=mlp(32,128,4*sum(self.sizes))
        self.dyn=mlp(272,384,256)
        self.register_buffer('blocked',torch.arange(4).repeat_interleave(256)[None,:]>torch.tensor([3,0,1,2,3,3])[:,None])
    def fuse(self,frames,history,attention=False):
        n=len(frames)
        patches=(frames+self.pos.to(frames.dtype)).flatten(1,2)
        x,w=self.cross(self.q.expand(n,-1,-1),patches,patches,attn_mask=self.blocked,need_weights=attention)
        if attention:self.attention=w.detach().float().reshape(n,6,4,16,16).cpu()
        x=x+self.q
        def norm(v):return F.layer_norm(v.float(),(v.shape[-1],))
        t=norm(self.out[0](x[:,0]))
        def join(a,d):
            return torch.cat([t,norm(self.out[1](a)).flatten(1),norm(self.out[2](d))],-1)
        d=x[:,5]
        if self.dyn_history is not None:
            d=d+self.dyn_history(history.flatten(1))
        z=join(x[:,1:5]+self.action(history),d)
        g=join(x[:,1:5],x[:,5])
        return z,g
    def objective(self,f,a):
        return self.latent_objective(*self.encode(f,a),a)

    def latent_objective(self,z,g,a):
        t,u,d=self.mask
        if getattr(self,'time_ranking',False):
            from axes_temporal_rank import temporal_rank
            value,accuracy=temporal_rank(g)
            ce=value.mean()
            order=ce.new_zeros(())
        else:
            i,j=torch.triu_indices(11,11,1,device=a.device)
            diff=((g[:,j]-g[:,i])*t).abs()
            labels=(j-i-1).expand(len(a),-1)
            ce=F.cross_entropy(self.time(diff).transpose(1,2),labels,weight=1/torch.arange(10,0,-1,device=a.device).float())
            order=F.smooth_l1_loss(diff.norm(dim=-1)/t.sum().sqrt(),(labels+1).float().sqrt()*.45)
        x=torch.cat([z,g])*u
        logits=self.idm(torch.cat([x[:,:-1],x[:,1:],x[:,1:]-x[:,:-1]],-1)).reshape(-1,sum(self.sizes))
        action=0.
        for k,l in enumerate(logits.split(self.sizes,-1)):
            vals=getattr(self,'v'+str(k))
            y=a[:,4:,:,k].flatten().repeat(2)
            inds=torch.searchsorted(vals,y).clamp_max(len(vals)-1)
            action=action+F.cross_entropy(l,inds.masked_fill(vals[inds]!=y,-100))*.25
        # Slot j in state i corresponds to the action entering frame i+j.
        slots=z[:,:,128:256].reshape(len(z),11,4,32)
        ix=torch.arange(11,device=a.device)[:,None]+torch.arange(4,device=a.device)
        labels=a[:,ix]
        hist=0.
        for k,l in enumerate(self.readout(slots).reshape(-1,sum(self.sizes)).split(self.sizes,-1)):
            vals=getattr(self,'v'+str(k))
            y=labels[...,k].flatten().contiguous()
            inds=torch.searchsorted(vals,y).clamp_max(len(vals)-1)
            hist=hist+.25*F.cross_entropy(l,inds.masked_fill(vals[inds]!=y,-100))
        overlap=F.mse_loss(slots[:,:-1,1:],slots[:,1:,:3])
        z=z[:,:,256:]
        if getattr(self,'gru_only',False):
            one=roll=z.new_zeros(())
        else:
            act=normalize(a[:,4:])
            one=F.mse_loss(self.advance(z[:,:-1],act),z[:,1:].detach())
            h=z[:,0]
            rollout=[]
            for cmd in act.unbind(1):
                h=self.advance(h,cmd)
                rollout.append(h)
            roll=F.mse_loss(torch.stack(rollout,1),z[:,1:].detach())
        spread=(.5-z.flatten(0,1).std(0)).relu().mean()
        metrics=dict(time=ce,order=order,action=action,one=one,roll=roll,spread=spread,hist=hist,overlap=overlap)
        if getattr(self,'time_ranking',False):
            metrics['rank_acc']=accuracy.mean()
        loss=.3*ce+order+action+one+.2*roll+spread+.25*hist+.1*overlap
        return loss,metrics
