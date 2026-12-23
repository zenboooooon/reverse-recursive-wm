from pathlib import Path
import json,os,csv
import pandas as pd,numpy as np
W=Path('reference');O=Path(__file__).parent
def read(p):return json.loads(p.read_text())
info=read(W/'comparison.json')
models=info['primary']|{k+'5':info['results'][k] for k in ['A','branch']}
rows=[];cem=[]
for k,v in models.items():
 tab=W/v['table'];meta=read(tab.parent/'summary.json')
 from verify import archive
 data=archive(k)
 for i,r in enumerate(csv.DictReader(tab.open())):
  sid=r['site'];site=sid.split('_',1)[1]
  paper='costs' in data
  z={key:v[i] for key,v in data.items()}
  h=z['hits'].astype(int);m=h.sum()
  assert len(h)==4096 and m==int(r['hits4096'])
  if paper:
   scores=z['costs'];order=np.argsort(scores,kind='stable')
   if k in ['lewm','actswm']:
    for j,(c,a) in enumerate(zip(scores.reshape(8,-1),h.reshape(8,-1))):
     cem.append(dict(model=k,site=site,round=j+1,cost=c.min(),rate=a.mean(),oracle=int(a.any()),pick=a[c.argmin()]))
   singles={}
  else:
   rank=pd.DataFrame({key:z[key] for key in meta['keys']}).rank().sum(axis=1).to_numpy()
   order=np.argsort(rank,kind='stable')
   singles={key:h[z[key].argmin()] for key in ['time','t_mid','mean']}
   singles['rank_first']=h[order[0]]
   top=order[:meta['k']]
   assert top[np.argmin(z['t_mid'][top])]==int(r['index'])
  assert h[int(r['index'])]==int(r['hit'])
  rows.append(dict(model=k,site=site,hit=int(r['hit']),hits=m,oracle=int(m>0),unique=len(set(map(bytes,z['wires']))),**singles,
      **{f'top{n}':int(h[order[:n]].any()) for n in [1,4,16,32,64]},
      **{f'random{n}':1-np.prod(1-m/(4096-np.arange(n))) for n in [1,4,16,32,64]}))
 print(k,flush=True)
pd.DataFrame(rows).to_csv(O/'ranking.csv',index=False)
pd.DataFrame(cem).to_csv(O/'cem.csv',index=False)
