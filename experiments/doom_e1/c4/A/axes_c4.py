"""C4: four aligned action queries and direct action-conditioned dynamics."""
import math,os
from axes_cb import (Model as C, D as PREV, OLD, N, data, batch, save, normalize, torch, nn,
                     F, mlp, np, json, mlflow, time, write, exclusive)
from e1_fixed10_branches import DEST,EXPANDED_MANIFEST
D=PREV.with_name('axes_v3')
JOBS=[('C4',s) for s in [17,29,41]]

class Branches:
    def __init__(self):
        self.rows=json.loads(EXPANDED_MANIFEST.read_text())['records']
        allowed=set(json.loads((OLD/'train_ids.json').read_text()))
        assert len(self.rows)==4320 and all(r['segment'] in allowed and r['split']=='train' and r['branches']==8 for r in self.rows)
    def get(self,seed,step,full_history=False):
        ids=np.random.default_rng([seed,step,718]).choice(len(self.rows),4,replace=False)
        starts,ends,commands=[],[],[]
        for i in ids:
            p=DEST/self.rows[i]['directory']
            starts.append(np.load(p/'history.npy'))
            ends.append(np.load(p/'future.npy',mmap_mode='r')[:,:5].copy())
            commands.append(np.load(p/'actions.npy')[:,(0 if full_history else 4):9])
        return [torch.from_numpy(np.stack(a)).cuda() for a in (starts,ends,commands)]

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
        if attention:self.attention=w.detach().float().reshape(n,-1,4,16,16).cpu()
        x=x+self.q
        def norm(v):return F.layer_norm(v.float(),(v.shape[-1],))
        t=norm(self.out[0](x[:,0]))
        if getattr(self,'ta_only',False):
            def ta(a):
                return torch.cat((t,norm(self.out[1](a)).flatten(1)), -1)
            return ta(x[:,1:]+self.action(history)),ta(x[:,1:])
        def join(a,d):
            return torch.cat([t,norm(self.out[1](a)).flatten(1),norm(self.out[2](d))],-1)
        d=x[:,5]
        if self.dyn_history is not None:
            d=d+self.dyn_history(history.flatten(1))
        z=join(x[:,1:5]+self.action(history),d)
        g=join(x[:,1:5],x[:,5])
        return z,g
    def advance(self,state,cmd):
        prediction=self.dyn(torch.cat([state,cmd],-1)).float()
        return state+prediction if getattr(self,'residual',False) else prediction
    def branch_loss(self,starts,ends,actions):
        n,k=ends.shape[:2]
        with torch.no_grad():
            f=self.visual(torch.cat([starts.flatten(0,1),ends.flatten(0,2)]))
            a=f[:4*n].reshape(n,4,256,512)
            b=f[4*n:].reshape(n,k,5,256,512)
            first=torch.cat([a[:,None,1:].expand(-1,k,-1,-1,-1),b[:,:,:1]],2)
            inputs=torch.cat([a,first.flatten(0,1),b[:,:,1:].flatten(0,1)])
            target=self.fuse(inputs,inputs.new_zeros(len(inputs),4,16))[1][:,256:]
            h=target[:n,None].expand(-1,k,-1)
            goals=target[n:].reshape(2,n,k,256)
        losses=[];acc=[]
        for j,cmd in enumerate(normalize(actions).unbind(2),1):
            h=self.advance(h,cmd)
            if j not in (1,5):continue
            y=goals[int(j==5)]
            def centered(v):return F.normalize(v-v.mean(1,keepdim=True),dim=-1)
            sim=torch.bmm(centered(h),centered(y).transpose(1,2)).float()/.1
            labels=torch.arange(k,device=h.device).expand(n,k)
            losses.append(F.cross_entropy(sim.transpose(1,2),labels)+F.mse_loss(h,y))
            acc.append((sim.argmax(2)==labels).float().mean())
        return sum(losses)/2,acc
    def objective(self,f,a):
        return self.latent_objective(*self.encode(f,a),a)

    def latent_objective(self,z,g,a):
        t,u,d=self.mask
        if getattr(self,'time_ranking',False):
            from axes_temporal_rank import temporal_rank
            value,accuracy=temporal_rank(g,width=getattr(self,"time_dim",128))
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
        start=getattr(self,"time_dim",128)
        slots=z[:,:,start:start+128].reshape(len(z),11,4,32)
        ix=torch.arange(11,device=a.device)[:,None]+torch.arange(4,device=a.device)
        labels=a[:,ix]
        hist=0.
        for k,l in enumerate(self.readout(slots).reshape(-1,sum(self.sizes)).split(self.sizes,-1)):
            vals=getattr(self,'v'+str(k))
            y=labels[...,k].flatten().contiguous()
            inds=torch.searchsorted(vals,y).clamp_max(len(vals)-1)
            hist=hist+.25*F.cross_entropy(l,inds.masked_fill(vals[inds]!=y,-100))
        overlap=F.mse_loss(slots[:,:-1,1:],slots[:,1:,:3])
        if getattr(self,'ta_only',False):
            metrics=dict(time=ce,action=action,hist=hist,overlap=overlap,rank_acc=accuracy.mean())
            return .3*ce+action+.25*hist+.1*overlap,metrics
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
