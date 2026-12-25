"""Run python3 outputs/figures/plot_results.py from the Mini TIGER checkout. Requires matplotlib and Arial."""
from pathlib import Path
import math, json
from collections import Counter
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.font_manager import FontProperties, findfont
import matplotlib.patheffects as pe
import numpy as np

out = Path(__file__).resolve().parent
data = out.parents[1]/"data/processed"
res = out.parent/"results"
def read(p):
    return json.loads(p.read_text(encoding="utf8"))
for weight in ["normal","bold"]:
    print(findfont(FontProperties(family="Arial",weight=weight),fallback_to_default=False))
ink="#172f42"
gray="#526779"
colors=["#78869b","#3275ae","#d18a2f","#118474"]
mpl.rcParams.update({"font.family":"Arial","font.size":12,"text.color":ink,"axes.labelcolor":ink,
    "xtick.color":gray,"ytick.color":gray,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#bac8d1","axes.spines.left":False,"xtick.major.size":0,"ytick.major.size":0,
    "axes.axisbelow":True,"grid.color":"#dfe7ec","grid.linewidth":.8})
names=["Popularity","ItemCF","Two-Tower V2","Mini TIGER"]
files=["popularity","itemcf","two_tower_v2_exact","tiger_v1"]
test=read(data/"test.json")
n=len(test)
assert all(len(v)==1 for v in test.values())
pred=[]
ks=[10,20,50]
metrics=[]
for key in files:
    p=read((data/"tiger" if key=="tiger_v1" else data)/(key+"_unified_topk.json"))
    expected=read(res/(key+"_unified.json"))
    assert test.keys()<=p.keys() and expected["num_users"]==n
    ranks=[p[u].index(v[0])+1 if v[0] in p[u] else 9999 for u,v in test.items()]
    results=[[sum(1 if m==0 else 1/math.log2(r+1) for r in ranks if r<=k)/n for k in ks] for m in range(2)]
    for i,metric in enumerate(["Recall","NDCG"]):
        for j,k in enumerate(ks):
            assert abs(results[i][j]-expected[f"{metric}@{k}"])<1e-10,(key,metric,k)
    metrics.append(results)
    pred.append(p)
    print(key,results,Counter(len(set(p[u][:50])) for u in test).most_common(4))
candidates,hits=Counter(),Counter()
for u,(target,) in test.items():
    masks={}
    for i,p in enumerate(pred):
        for item in p[u][:50]:
            masks[item]=masks.get(item,0)|(1<<i)
    candidates.update(masks.values())
    hits[masks.get(target,0)]+=1
assert sum(hits.values())==n
for i in range(4):
    assert sum(v for k,v in hits.items() if k&(1<<i))==round(n*metrics[i][0][-1])
    assert sum(v for k,v in candidates.items() if k&(1<<i))==sum(len(set(pred[i][u][:50])) for u in test)
print("candidates",candidates,"hits",hits)
for counts in (candidates,hits):
    print("ItemCF & TIGER",sum(v for k,v in counts.items() if k&10==10),"TIGER beyond ItemCF",sum(v for k,v in counts.items() if k&10==8))
def legend(f,y):
    f.legend([mpl.patches.Patch(color=c) for c in colors],names,loc="center",bbox_to_anchor=(.5,y),ncol=4,frameon=False,handlelength=1.2,columnspacing=2.8)
def save(f,name):
    f.savefig(out/(name+".png"),dpi=240,facecolor="white")
    plt.close(f)
f=plt.figure(figsize=(14,4.55))
legend(f,.925)
for i,label in enumerate(["Recall@K (%)","NDCG@K"]):
    ax=f.add_axes([.068+i*.507,.115,.412,.72])
    ax.set_ylabel(label,labelpad=10)
    for j,col in enumerate(colors):
        y=np.array(metrics[j][i])*(1 if i else 100)
        bars=ax.bar(np.arange(3)+(j-1.5)*.222,y,width=.204,color=col)
        ax.bar_label(bars,fmt="%.4f" if i else "%.2f",padding=4,fontsize=9.6)
    ax.set_xticks(range(3),["K = "+str(k) for k in ks])
    ax.tick_params(pad=8)
    ax.set_xlim(-.51,2.51)
    ax.set_ylim(0,.096 if i else 18.5)
    ax.set_yticks(np.arange(5)*(.02 if i else 4))
    ax.grid(axis="y")
save(f,"01_retrieval_performance")

ellipses=[[0.35,0.4,140],[0.45,0.5,140],[0.55,0.5,40],[0.65,0.4,40]]
xy=[[0,0],[0.154,0.392],[0.37,0.716],[0.238,0.596],[0.63,0.716],[0.299,0.286],[0.5,0.656],[0.392,0.56],[0.846,0.392],[0.5,0.172],[0.701,0.286],[0.622,0.248],[0.762,0.596],[0.378,0.248],[0.608,0.56],[0.5,0.36]]
def draw_overlap(ax,counts):
    ax.set(xlim=(0,1),ylim=(.055,.845),aspect="equal")
    ax.axis("off")
    for (x,y,angle),c in zip(ellipses,colors):
        ax.add_patch(Ellipse((x,y),.72,.45,angle=angle,facecolor=mpl.colors.to_rgba(c,.195),edgecolor=c,lw=1.8))
    for k in range(1,16):
        x,y=xy[k]
        ax.text(x,y,f"{counts[k]:,}",ha="center",va="center",fontsize=10.3 if k in (5,10,11,13) else 12.7,weight="bold",
                path_effects=[pe.withStroke(linewidth=2.2,foreground="#ffffffcc")])
f=plt.figure(figsize=(14,5.8))
legend(f,.936)
for i,counts in enumerate([candidates,hits]):
    draw_overlap(f.add_axes([.015+i*.493,.008,.477,.872]),counts)
save(f,"02_top50_overlap")
for name,counts in [("02a_top50_pairs",candidates),("02b_top50_hits",hits)]:
    f=plt.figure(figsize=(7.6,6.1))
    f.legend([mpl.patches.Patch(color=c) for c in colors],names,loc="center",bbox_to_anchor=(.5,.94),ncol=4,frameon=False,handlelength=1,columnspacing=1.25,fontsize=11)
    draw_overlap(f.add_axes([.02,.01,.96,.88]),counts)
    save(f,name)
uniform=sorted(read(res/"tiger_rqvae_ablation.json"),key=lambda r:r["codebook_size"])
mixed=sorted(read(res/"tiger_rqvae_mixed_ablation.json"),key=lambda r:r["codebook_sizes"])
for r in uniform+mixed:
    total=r["collisions"]+r["unique_sids"]
    assert total==4344 and math.isclose(r["collisions"]/total,r["collision_rate"])
    print(r.get("codebook_sizes",r.get("codebook_size")),r["collision_rate"],r["unique_sids"])
f=plt.figure(figsize=(14,4.2))
for i,rows in enumerate([uniform,mixed]):
    ax=f.add_axes([.074+i*.496,.19,.415,.745])
    ax.set_ylabel("SID collision rate",labelpad=9)
    vals=np.array([r["collision_rate"] for r in rows])*100
    ax.set_ylim(0,30)
    ax.set_yticks(range(0,31,5),[f"{v}%" for v in range(0,31,5)])
    ax.grid(axis="y")
    ax.tick_params(pad=8)
    if i:
        labels=[" / ".join(map(str,r["codebook_sizes"])) for r in rows]
        bars=ax.bar(np.arange(len(rows)),vals,color=colors[1],width=.58)
        ax.bar_label(bars,fmt="%.2f%%",padding=6,fontsize=12,weight="bold")
        ax.set_xticks(range(len(rows)),labels,fontsize=11)
        ax.set_xlabel("Codes in layers 1 / 2 / 3",labelpad=13)
    else:
        x=[r["codebook_size"] for r in rows]
        ax.plot(x,vals,"o-",color=colors[3],lw=2.7,ms=10,mec="white",mew=1.5)
        for a,v in zip(x,vals):
            ax.annotate(f"{v:.2f}%",(a,v),xytext=(12 if a==128 else 0,14),textcoords="offset points",ha="center",weight="bold")
        ax.set_xticks(x)
        ax.margins(x=.13)
        ax.set_xlabel("Codes per layer",labelpad=13)
save(f,"03_codebook_collisions")



