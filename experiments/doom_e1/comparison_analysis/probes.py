import csv,json,sys,os,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
from torch.nn.functional import cosine_similarity as cos
from experiments.doom_baselines.data import UVData,make_batch
from experiments.doom_baselines.common import Config,decode_actions,encode_actions,Inputs
from experiments.doom_baselines.propose import negatives,load_model,generate
from experiments.doom_baselines.sites import sites
from experiments.doom_baselines.metrics import _accuracy
from experiments.doom_baselines.replay_baseline import _runtime
from tempfile import TemporaryDirectory
D=Path.cwd(); W=D/'reference'; O=Path(__file__).parent
def read(p):return json.loads(p.read_text())
def save(file,rows):
 with (O/file).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
from inference import restore,system
from verify import STATES

def load(name,uv):
 model=system(name,restore(name),uv,'cpu')
 if name in ('actswm','lewm','lewam','injepa'):return model
 return model.encoder,model.tgru
@torch.no_grad()
def probe(name,uv,pool,model):
 from e1_fixed10 import normalize
 rows=[];t=time.time()
 for i,s in enumerate(pool[:54:6] if name=='injepa' else pool):
  f,a=uv.window(s.segment,s.tick)
  batch=make_batch(f[None],a[None],'cpu')
  x=batch.inputs
  seed=17+int(s.session[:8],16)+s.tick
  neg=negatives(uv,pool,s,seed,'cpu')
  cmds=torch.cat((batch.actions[:,None],neg,torch.zeros_like(neg[:,:1])),dim=1)
  if isinstance(model,tuple):
   e,net=model
   y=e.encode(torch.as_tensor(f[None]),torch.as_tensor(a[None]))[0]
   pred=net(y[:,:1].expand(-1,6,-1).reshape(6,-1).contiguous(),normalize(decode_actions(cmds[0])))
   truth=y[0,1:,:128]
  else:
   pred=model.rollout(Inputs(x.frames,x.past,torch.zeros_like(x.goal)),cmds)[0]
   truth=model.encoder(batch.future)[0]
  r=dict(model=name,site=s.name)
  for h in (1,5,10):
   p=pred[:,h-1].flatten(1);y=truth[h-1].flatten()
   c=cos(p,y[None]);d=(p-y).square().mean(-1)
   cost=(p-y).abs().mean(-1) if name=="injepa" else d
   for k in (3,5):r[f'acc{k}_{h}']=_accuracy(cost[:k][None],torch.zeros(1,dtype=torch.long))
   r.update({k+str(h):float(v) for k,v in dict(rec=c[0],noop=c[-1],gap=c[0]-c[-1],response=1-cos(p[:1],p[-1:])[0],win=c[0]>c[-1],negwin=(c[0]>c[1:5]).float().mean(),pos_vs_neg=c[0]-c[1:5].mean(),mse=d[0],mse0=d[-1]).items()})
  rows.append(r)
  if i%10==0 or name=='injepa':print(name,i+1,time.time()-t,flush=True)
 save(name+'.csv',rows)
def refinement(uv,pool,model):
 (O/"refine").mkdir(exist_ok=True)
 rows=[];t=time.time()
 for i,s in enumerate(pool[:54:6] if name=='injepa' else pool):
  obs=uv.observation(s.segment,s.tick,'cpu')
  seed=17+int(s.session[:8],16)+s.tick
  rec={}
  for n in (0,5):
   model.refine_steps=n
   v,_=generate(model,obs,32,seed)
   rec[str(n)]=v
  (O/'refine'/f'{s.name}.json').write_text(json.dumps(rec))
  if i%5==0: print(i+1,time.time()-t,flush=True)
if __name__=='__main__':
 name=sys.argv[1]
 uv=UVData(D,Config(channels=5 if name in ('A','branch','forward','no_goal','A5','branch5') else 3))
 pool=sites(uv,'debug90')
 if name=='refine':refinement(uv,pool,load('lewam',uv))
 else:probe(name,uv,pool,load(name,uv))
