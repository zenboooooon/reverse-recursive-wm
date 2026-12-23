"""C then B, end-to-end RGBDM. Temporal code has no action input."""
import torch,math,time,json,os
import numpy as np
from torch import nn
from torch.nn import functional as F
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from model import encoder as ENC
D = Path("runs/axes_v2")
OLD = Path("runs/axes_v1")
def vocab():
    return json.loads(Path("inputs/vocab.json").read_text())

def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))
from e1_fixed10 import normalize
from map01_latent_queue import exclusive,write
import mlflow

N=3000
JOBS=[(k,s) for k in ['C','B'] for s in [17,29,41]]
class Model(nn.Module):
    def __init__(self,kind,values=None):
        super().__init__()
        self.kind=kind
        cfg=ENC.ModelConfig(image_size=192,channels=5,patch_size=12,width=512,spatial_layers=2,temporal_layers=2,history_actions=0)
        self.vit=ENC.SpatialViT(cfg)
        vs=vocab() if values is None else values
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
        else:
            raise ValueError("Only C4 is used in this comparison")

    def visual(self,f):
        if self.kind=='B':return self.vit(f.float()/255)
        v=self.vit
        p=v.patch_embed(f.float()/255).flatten(2).transpose(1,2)
        x=torch.cat((v.cls.expand(len(f),-1,-1),p),1)+v.position
        return v.output_norm(v.blocks(x)[:,1:])
    def fuse(self,frames,history,attention=False):
        n=len(frames)
        if self.kind=='C':
            patches=(frames+self.pos.to(frames.dtype)).flatten(1,2)
            x,weights=self.cross(self.q.expand(n,-1,-1),patches,patches,need_weights=attention)
            if attention:self.attention=weights.detach().float().reshape(n,3,4,16,16).cpu()
            x=x+self.q
            act=self.action(history.flatten(1)).reshape(n,2,512)
            g=[head(x[:,j]) for j,head in enumerate(self.out)]
            z=[g[0]]+[self.out[j](x[:,j]+act[:,j-1]) for j in (1,2)]
        else:
            valid=torch.ones(n,4,device=frames.device,dtype=torch.bool)
            x=self.enc.fuse(frames.repeat(2,1,1),history.repeat(2,1,1),torch.cat((valid,~valid)))
            zz,gg=self.out(x).chunk(2)
            g=gg.split([128,128,256],-1)
            z=[g[0],*zz.split([128,128,256],-1)[1:]]
        def norm(xs):return torch.cat([F.layer_norm(v.float(),(v.shape[-1],)) for v in xs],-1)
        return norm(z),norm(g)
    def encode(self,f,a,attention=False):
        ix=torch.arange(11,device=a.device)[:,None]+torch.arange(4,device=a.device)
        v=self.visual(f.flatten(0,1)).unflatten(0,(len(f),14))
        z,g=self.fuse(v[:,ix].flatten(0,1),normalize(a)[:,ix].flatten(0,1),attention)
        return z.reshape(-1,11,512),g.reshape(-1,11,512)
    def objective(self,f,a):
        z,g=self.encode(f,a)
        t,u,d=self.mask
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
        z=z*d
        act=normalize(a[:,4:])
        def advance(x,cmd):return x+self.dyn(torch.cat([x,cmd],-1))*d
        def mse(x,target):return (x-target.detach()).square().sum(-1).mean()/d.sum()
        one=mse(advance(z[:,:-1],act),z[:,1:])
        h=z[:,0]
        rollout=[]
        for cmd in act.unbind(1):
            h=advance(h,cmd)
            rollout.append(h)
        roll=mse(torch.stack(rollout,1),z[:,1:])
        spread=(.5-z.flatten(0,1).std(0)).relu().dot(d)/d.sum()
        metrics=dict(time=ce,order=order,action=action,one=one,roll=roll,spread=spread)
        loss=.3*ce+order+action+one+.2*roll+spread
        return loss,metrics

def save(obj,path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)

def data(split):
    a=torch.load(OLD/f'{split}.pt',mmap=True,weights_only=True)['a'].cuda()
    frames=np.load(D/f'{split}.npy',mmap_mode='r')
    assert len(frames)==len(a)
    return frames,a

def batch(data,idx):
    f,a=data
    return torch.from_numpy(f[idx]).cuda(),a[idx]
