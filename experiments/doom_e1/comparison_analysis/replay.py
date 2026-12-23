from probes import *
from experiments.doom_baselines.replay_baseline import _runtime
from experiments.doom_baselines.common import pack_wire
from experiments.doom_baselines.metrics import _reconstruction

from concurrent.futures import ThreadPoolExecutor
uv=UVData(D,Config());pool=sites(uv,'debug90')
runtime=_runtime(D)
models=read(W/'comparison.json')['primary'];models.update({t+'5':dict(table=t+'/aggregate/selected90.csv') for t in ('branch','A')})
plans={k:{row["site"].split('_',1)[1]:row for row in csv.DictReader(open(W/v['table']))} for k,v in models.items()}
inj={r['site'].split('_',1)[1]:r['wire_hex'] for r in csv.DictReader(open(W/'paper/injepa/replay/selected90.csv'))}
def unpack(w):
 x=np.frombuffer(bytes.fromhex(w),np.int8).astype(np.int32).reshape(1,10,4,4)
 x[...,2]*=256
 return torch.tensor(x)
def run(s):
 name=s.name
 ref=STATES[name]
 seed=ref['seed']
 moves=uv.commands(s.segment,s.tick+4*np.arange(1,11)).reshape(40,4)
 teacher=runtime.engine.native_to_wire(moves[:,:3],moves[:,3])
 wires={}
 if sys.argv[1]=='refine':
  item=read(O/'refine'/(name+'.json'))
  for k,value in item.items():
   for j,x in enumerate(value['wires']):wires[f'{k}-{j}']=x
 else:
  wires={k:v[name]['wire_hex'] for k,v in plans.items()}
  if s in pool[:54]:
   wires['injepa']=inj[name]
  j,t=uv.plan[np.random.default_rng(seed).integers(len(uv))]
  draw=uv.commands(uv.train[j]['id'],t+4*np.arange(1,11))
  wires.update(noop=bytes(160).hex(),random=pack_wire(encode_actions(torch.as_tensor(draw[None])))[0].hex(),human=teacher.hex())
  for k in ['actswm','lewm','lewam']:
   raw=np.frombuffer(bytes.fromhex(wires[k]),np.int8).reshape(-1,4).copy()
   raw[:,:2]=raw[:,:2].clip(-50,50)
   wires[k+'-clip']=raw.tobytes().hex()
  for k in ['A','branch','no_goal','forward','human']:
   wires[k+'-zero10']=wires[k][:-32]+bytes(16).hex()
   wires[k+'-zero7to10']=wires[k][:-128]+bytes(64).hex()
 with TemporaryDirectory() as folder:
  fork=runtime.engine.ReplayFork(runtime.ctx,Path(folder),s.demo,s.movie)
  cut=(s.tick+s.movie["outgoing_command_offset"])*4
  assert teacher==fork.original[cut:cut+160]
  before,states=runtime.batch(fork,fork.original[:cut],list(wires.values()))
  assert before==ref['start']
 target=ref['target']
 out=[]
 for (k,wire),state in zip(wires.items(),states,strict=True):
  x=runtime.endpoint(state,target)
  if k in plans: assert int(x['reached'])==int(plans[k][name]['hit'])
  if k=='human':assert x['distance']==0 and x['heading']==0
  row=dict(model=k,site=name,session=s.session,level=s.level,already=ref['stats']['already_reached'],hit=int(x['reached']),dist=x['distance'],yaw=x['heading'],pos=int(x['distance']<=36),angle=int(x['heading']<=15))
  if sys.argv[1]=='refine':
   r,j=k.split('-');v=item[r];row.update(cost=v['costs'][int(j)],selected=int(v['selected']==int(j)),round=r,candidate=j,speed=v['ms'])
  else:
   a,b=encode_actions(unpack(wire)),encode_actions(unpack(teacher.hex()))
   row.update(_reconstruction(a,b))
   row.update(last_exact=int(wire[-32:]==teacher.hex()[-32:]),exact=int(wire==teacher.hex()),buttons=int((a.unflatten(-1,(4,9))[...,3:]>.5).sum()),predturn=float((a.unflatten(-1,(4,9))[...,2]*180).abs().mean()),predmove=float((a.unflatten(-1,(4,9))[...,:2]*127).abs().mean()))
  out.append(row)
 return out
if __name__=='__main__':
 with ThreadPoolExecutor(3) as ex:
  results=[row for block in ex.map(run,pool) for row in block]
 save(sys.argv[1]+'_replay.csv',results)
 print(len(results))
