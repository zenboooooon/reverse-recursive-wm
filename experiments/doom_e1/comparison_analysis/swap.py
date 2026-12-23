from probes import *
from experiments.doom_baselines.replay_baseline import _runtime
from axes_reverse_wm import ReverseWM
from axes_selection import select
from axes_variants import ForwardWM
from e1_fixed10 import normalize
from axes_local import head
from unittest.mock import patch
import pandas as pd
@torch.no_grad()
def run(tag):
 uv=UVData(D,Config(channels=5));pool=sites(uv,'debug90')
 runtime=_runtime(D)
 folder=W/tag/('aggregate20k' if tag in ('A','branch') else 'aggregate')
 ck=restore(tag)
 e,net=load(tag,uv)
 e.time_ranking=True
 model=(ForwardWM if tag=='forward' else ReverseWM)(e,'C')
 model.bridge.load_state_dict(ck['bridge'])
 model.bridge.reverse.direct_prediction=True
 model.tgru=net
 with patch.object(torch.nn.Module,'cuda',lambda self:self):model.local_head=head()
 model.local_head.load_state_dict(ck['local_head']);model.eval()
 features=[]
 for s in pool:
  f,a=uv.window(s.segment,s.tick)
  features.append((e.visual(torch.tensor(np.stack([f[:4],f[-4:]])).flatten(0,1)).unflatten(0,(2,4)),normalize(torch.tensor(np.stack([a[:4],a[-4:]])))))
 print('encoded',tag,flush=True)
 rows=[]
 for i,s in enumerate(pool):
  peers=[j for j,p in enumerate(pool) if p.level==s.level and p.session!=s.session]
  j=peers[[j for j,p in enumerate(pool) if p.session==s.session].index(i)]
  assert pool[j].session!=s.session
  f,a=features[i];g,b=features[j]
  z=e.fuse(f[:1],a[:1])[0]
  wires={}
  for key,im,act in [('original',f,a),('image',g,a),('action',f,b),('both',g,b)]:
   goal=e.fuse(im[1:],act[1:])[int(tag=='no_goal')]
   commands,scores,_=select(model,z,goal,32,20.,torch.Generator().manual_seed(int(s.session[:8],16)+s.tick+17))
   rank=pd.DataFrame({k:scores[k].numpy() for k in ['time','t_mid']}).rank().sum(axis=1)
   top=np.argsort(rank.to_numpy(),kind='stable')[:4]
   cmd=commands[top[scores['t_mid'][top].argmin()]].int().numpy().reshape(-1,4)
   wires[key]=runtime.engine.native_to_wire(cmd[:,:3],cmd[:,3]).hex()
  if tag=='no_goal':assert wires['action']==wires['original'] and wires['image']==wires['both']
  ref=STATES[s.name]
  with TemporaryDirectory() as folder:
   fork=runtime.engine.ReplayFork(runtime.ctx,Path(folder),s.demo,s.movie)
   cut=(s.tick+s.movie['outgoing_command_offset'])*4
   before,states=runtime.batch(fork,fork.original[:cut],list(wires.values()))
   assert ref['start']==before
  for key,state in zip(wires,states):
   v=runtime.endpoint(state,ref['target'])
   rows.append(dict(model=tag,site=s.name,alternative=pool[j].name,swap=key,change=int(wires[key]!=wires['original']),hit=int(v['reached']),dist=v['distance'],yaw=v['heading']))
  if i%20==0:print(tag,i,flush=True)
 save(tag+'_swap.csv',rows)
run(sys.argv[1])
