"""Plot matched XY views of successful and unsuccessful native game trajectories."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from e1_fixed10_trace32 import DEST

SUCCESS,FAIL="#00766d","#ba5230"
plt.rcParams.update({"font.family":["Noto Sans CJK JP","DejaVu Sans"],"pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False})


def draw(record, number):
    paths=record["paths"]
    reached=record["success"]
    start,goal=record["start"],record["target"]
    points=np.vstack((paths[:,:,:2].reshape(-1,2),goal[:2]))
    lo,hi=points.min(0),points.max(0)
    center=(lo+hi)/2
    half=max(20,(hi-lo).max()*0.58)
    fig,axes=plt.subplots(1,2,figsize=(11.7,6.85))
    fig.subplots_adjust(left=.09,right=.975,bottom=.15,top=.73,wspace=.24)
    fig.text(.076,.936,f'{record["level"]}   地点 {number:02d} / 54',fontsize=20,weight="bold")
    fig.text(.077,.885,f'収録 {str(record["session"])[:12]}    開始フレーム {record["frame"]}    温度 1 ・ 32候補 ・ 40 tic',fontsize=10)
    def position(v):
        return f'({v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f})   方位 {v[3]:.1f}°'
    fig.text(.077,.822,"開始 XYZ   "+position(start),fontsize=10.4)
    fig.text(.558,.822,"目標 XYZ   "+position(goal),fontsize=10.4)
    for ax,ok,color,name in zip(axes,(True,False),(SUCCESS,FAIL),("到達","未到達")):
        subset=paths[reached==ok]
        ax.set_title(f"{name}   {len(subset)} 本",color=color,weight="bold",fontsize=14,pad=8)
        for tr in subset:
            ax.plot(tr[:,0],tr[:,1],color=color,alpha=.67,lw=1.25,zorder=2)
            ax.scatter(*tr[-1,:2],color=color,s=12,alpha=.85,zorder=3)
        ax.scatter(*start[:2],s=65,marker="o",facecolor="white",edgecolor="#152b3a",lw=1.8,zorder=4)
        ax.scatter(*goal[:2],s=135,marker="*",facecolor="#f5c242",edgecolor="#382b13",lw=1,zorder=5)
        ax.set(xlim=(center[0]-half,center[0]+half),ylim=(center[1]-half,center[1]+half),
               aspect="equal",xlabel="X（マップ単位）",ylabel="Y（マップ単位）")
        for a in (ax.xaxis,ax.yaxis):
            a.set_major_locator(MaxNLocator(nbins=5))
            a.set_major_formatter(ScalarFormatter(useOffset=False))
        ax.tick_params(labelsize=8)
        ax.grid(True,alpha=.24,lw=.7)
    handles=[Line2D([],[],marker="o",mfc="white",mec="#152b3a",linestyle="none",label="開始"),
             Line2D([],[],marker="*",mfc="#f5c242",mec="#382b13",ms=13,linestyle="none",label="目標"),
             Line2D([],[],marker=".",color="#444",linestyle="none",label="各候補の終点")]
    fig.legend(handles=handles,ncol=3,loc="lower left",bbox_to_anchor=(.065,.041),frameon=False)
    fig.text(.077,.023,"XY平面への投影。到達条件は40 tic後のXYZ距離36以内、かつ方位差15°以内。",fontsize=9,color="#404c54")
    return fig


def main():
    records=[]
    for p in DEST.glob("*.npz"):
        with np.load(p) as data:
            records.append(dict(data))
    records.sort(key=lambda r:(str(r["level"]),str(r["session"]),int(r["frame"])))
    assert len(records)==54 and sum(int(r["success"].sum()) for r in records)==40
    example=int(np.argmax([min(r["success"].sum(),32-r["success"].sum()) for r in records]))
    with PdfPages(DEST/"trajectories.pdf") as pdf,(DEST/"coordinates.csv").open("w") as stream:
        writer=csv.writer(stream)
        writer.writerow(["page","map","session","start_frame","start_x","start_y","start_z","start_yaw_deg",
                         "goal_x","goal_y","goal_z","goal_yaw_deg","reached","missed"])
        for i,r in enumerate(records):
            fig=draw(r,i+1)
            pdf.savefig(fig)
            if i==example:
                fig.savefig(DEST/"example.png",dpi=150)
                print(r["level"],i+1,r["success"].sum(),r["start"],r["target"])
            plt.close(fig)
            writer.writerow([i+1,r["level"],r["session"],r["frame"],*r["start"],*r["target"],
                             r["success"].sum(),32-r["success"].sum()])

if __name__=="__main__":
    main()
