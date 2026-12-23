from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
import pandas as pd, numpy as np
P=Path(__file__).parent
for w in ['Regular','Bold']:
 fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{w}.ttc')
plt.rcParams.update({'font.family':FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(),'font.size':11,'text.color':'#163046','axes.labelcolor':'#163046','axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':'#48617a','ytick.color':'#163046','xtick.major.size':0,'ytick.major.size':0})
m=['branch','A','forward','no_goal','lewam','lewm','actswm']
labels=['分岐あり','逆方向 A','順方向 A','目標操作なし','LeWAM','LeWM','ActSWM']
r=pd.read_csv(P/'ranking_means.csv',index_col=0).loc[m]
d=pd.read_csv(P/'diagnostics.csv',index_col=0).loc[m]
fig,axs=plt.subplots(1,3,figsize=(13.5,5.2),gridspec_kw={'width_ratios':[1,1,1.35]})
fig.subplots_adjust(left=.119,right=.967,bottom=.21,top=.74,wspace=.18)
fig.text(.03,.895,'Doom E1    |    行動の識別・候補生成・最終選択',fontsize=18,weight='bold')
fig.text(.03,.815,'20,000更新   •   共通90地点   •   10操作を一括実行   •   目標の入力情報は手法により異なる',color='#49627a')
y=np.arange(7)
for i,(a,s,t,lim,c) in enumerate(zip(axs,[d.acc5_10*100,r.random1*100,r.oracle*90],['正解操作の5択識別率 (%)','全候補の成功率 (%)','成功候補あり ／ 最終到達 (地点数)'],[60,17,90],['#377799','#087f74','#dae5ed'])):
 a.set(ylim=[6.65,-.55],xlim=[0,lim],yticks=y,yticklabels=labels if i==0 else ['']*7)
 a.barh(y,s,color=c,height=.57)
 a.set_title(t,loc='left',fontsize=11,pad=12)
 if i==0:a.axvline(20,color='#d4772b',ls='--',lw=1.4)
 if i==2:
  a.barh(y,r.hit*90,color='#0a5b70',height=.57)
  for j,v in enumerate(r.hit*90):a.text(v+1,j,str(round(v)),va='center',fontsize=10,weight='bold')
 for j,v in enumerate(s):a.text(v+lim*.017,j,f'{v:.1f}' if i==0 else (f'{v:.2f}' if i==1 else str(round(v))),va='center',fontsize=10)
 a.grid(axis='x',color='#eef2f6');a.set_axisbelow(True)
fig.text(.03,.047,'左の破線は偶然水準の20%。中央は各地点4,096本を集計。右の薄色は成功候補を含む地点、濃色は選んだ1本で成功した地点。',fontsize=10)
fig.savefig(P/'comparison.png',dpi=155)
