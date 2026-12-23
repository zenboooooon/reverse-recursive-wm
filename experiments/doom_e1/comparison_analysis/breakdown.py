"""Frozen proposal pools, crossed selectors, and stratified replay checks."""
import numpy as np, pandas as pd
from pathlib import Path
import os,json
W=Path('reference'); O=Path(__file__).parent
info=json.loads((W/'comparison.json').read_text())
d=pd.read_csv(O/'main_replay.csv')
r=d[d.model=='noop'].set_index('site')
g=np.select([(r.dist<=36)&(r.yaw<=15),r.dist<=36,r.yaw<=15],['both','distance','yaw'],default='neither')
d['noop_pass']=d.site.map(dict(zip(r.index,g)))
s=d.groupby(['model','noop_pass']).hit.agg(['size','sum']).unstack().fillna(0).astype(int)
print(s.loc[['A','branch','forward','no_goal','actswm','lewm','lewam','A5','branch5','noop']])
s.to_csv(O/'strata.csv')
out=[]
for k in ['A','branch','forward','no_goal','A5','branch5']:
 v=info['results'][k[:-1]] if k.endswith('5') else info['primary'][k]
 tab=W/v['table']
 from verify import archive
 data=archive(k)
 for i,row in enumerate(pd.read_csv(tab).itertuples()):
  z={key:v[i] for key,v in data.items()}
  hit=z['hits'].astype(int)
  for keys in (['time','t_mid'],['time','mean','t_mid']):
   rank=pd.DataFrame({a:z[a] for a in keys}).rank().sum(axis=1)
   for n in (4,32):
    top=np.argsort(rank.to_numpy(),kind='stable')[:n]
    best=top[np.argmin(z['t_mid'][top])]
    if (len(keys)==3)==k.startswith('branch') and n==(32 if k.startswith('branch') else 4):assert int(row.index)==best
    out.append(dict(model=k,site=row.site,terms=len(keys),n=n,success=hit[best],coverage=hit[top].max(),expected=hit[top].mean()))
x=pd.DataFrame(out); x.to_csv(O/'selectors.csv',index=False)
print(x.groupby(['model','terms','n'])[['success','coverage','expected']].sum().round(2))
print(d.groupby('model').common54.sum() if 'common54' in d else pd.read_csv(O/'outcomes.csv')[['model','common54']])
