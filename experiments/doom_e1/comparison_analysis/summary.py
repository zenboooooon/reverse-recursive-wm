import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
O=Path(__file__).parent
def save(file,rows):pd.DataFrame(rows).to_csv(O/file,index=False,lineterminator="\r\n")
d=pd.read_csv(O/'main_replay.csv')
m=d.pivot(index='site',columns='model',values='hit')
rt=pd.read_csv(O/'ranking.csv')
tags=['A','branch','forward','no_goal','actswm','lewm','lewam','A5','branch5']
sr=[]
for a,b in [('A','forward'),('A','no_goal'),('branch','A'),('A','noop'),('no_goal','lewam'),('branch','noop'),('no_goal','noop'),('A','lewam'),('A','A5'),('branch','branch5')]:
 delta=m[a]-m[b];v=delta.groupby(delta.index.str.split('_').str[1]).sum().to_numpy()
 lo,hi=np.quantile(np.random.default_rng(17).choice(v,(20000,len(v))).sum(1)*100/90,[.025,.975])
 sr.append(dict(a=a,b=b,only_a=(delta>0).sum(),only_b=(delta<0).sum(),both=(m[a]*m[b]).sum(),session_win=(v>0).sum(),session_loss=(v<0).sum(),diff=delta.mean()*100,lower=lo,upper=hi))
save("paired.csv",sr)
allp=pd.concat([pd.read_csv(O/(k+'.csv')) for k in tags+['injepa']])
allp.groupby('model').mean(numeric_only=True).to_csv(O/'diagnostics.csv')
allp[allp.site.isin(allp[allp.model=='injepa'].site)].groupby('model').mean(numeric_only=True).to_csv(O/'diagnostics9.csv')
d.groupby(['level','model']).hit.sum().unstack().to_csv(O/'maps.csv')
u=d[d.model.isin(tags+['noop','random','injepa','human'])].groupby('model')
summ=u.mean(numeric_only=True)
summ['n']=u.site.size();summ['success']=u.hit.sum()
summ['median_xyz']=u.dist.median();summ['median_yaw']=u.yaw.median()
summ['outside_start']=d[d.already==0].groupby('model').hit.sum()
summ['outside_noop']=d[d.site.isin(m[m.noop==0].index)].groupby('model').hit.sum()
summ['common54']=d[d.site.isin(m[m.injepa.notna()].index)].groupby('model').hit.sum()
summ.to_csv(O/'outcomes.csv')
rt.groupby('model').mean(numeric_only=True).to_csv(O/'ranking_means.csv')
pd.read_csv(O/'cem.csv').groupby(['model','round']).mean(numeric_only=True).to_csv(O/'cem_means.csv')
for k in ['A','no_goal','forward']:
 p=O/(k+'_swap.csv')
 if p.exists():print(pd.read_csv(p).groupby('swap').agg({'change':'sum','hit':'sum','dist':'median','yaw':'median'}))
if (O/'refine_replay.csv').exists():
 x=pd.read_csv(O/'refine_replay.csv')
 g=x.groupby(['round','site'])
 print('refine',g.hit.mean().groupby('round').mean(),g.hit.max().groupby('round').sum(),g.cost.min().groupby('round').mean())
 print(x[x.selected==1].groupby('round')[['hit','dist','yaw']].agg({'hit':'sum','dist':'median','yaw':'median'}))
print('injepa9',allp[allp.model=='injepa'].mean(numeric_only=True).round(4).to_dict())
