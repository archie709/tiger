"""Run python3 outputs/figures/plot_beta.py. Requires Matplotlib and Arial."""
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont

out = Path(__file__).resolve().parent
experiment = out.parents[1] / "experiments/commitment_beta/results_all_10"
with (experiment / "beta_comparison.csv").open(encoding="utf-8-sig", newline="") as f:
    rows = sorted(csv.DictReader(f), key=lambda row: float(row["beta"]))
selection = json.loads((experiment / "selection.json").read_text())
beta = [float(row["beta"]) for row in rows]
assert len(set(beta)) == len(rows) == 10
assert all(row["rqvae_complete"] == row["tiger_complete"] == "True"
           and int(row["val_num_users"]) == 8317 for row in rows)
assert all(abs(1-int(row["unique_sids"])/int(row["items"])-float(row["collision_rate"])) < 1e-9 for row in rows)
best = max(rows, key=lambda r: (float(r["val_Recall@50"]), float(r["val_NDCG@50"]), -float(r["beta"])))
assert selection["scope"] == "validation_only" and float(best["beta"]) == selection["beta"]
for metric in ("Recall@50", "NDCG@50"):
    assert abs(float(best["val_"+metric])-selection["validation_metrics"][metric]) < 1e-9

for weight in ("normal", "bold"):
    findfont(FontProperties(family="Arial", weight=weight), fallback_to_default=False)
ink, gray, blue, green = "#172f42", "#526779", "#3275ae", "#118474"
mpl.rcParams.update({"font.family":"Arial","font.size":12,"text.color":ink,"axes.labelcolor":ink,
    "xtick.color":gray,"ytick.color":gray,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#bac8d1","axes.spines.left":False,"xtick.major.size":0,"ytick.major.size":0,
    "axes.axisbelow":True,"grid.color":"#dfe7ec","grid.linewidth":.8})

# The 10 tested settings are discrete categories. The shaded column marks the
# validation-selected beta. Hollow circles mark the best value of each metric.
panels = [
    ("collision_rate",100,"SID collision rate (%)",blue,(0,76),range(0,71,10),".2f",min),
    ("reconstruction_mse",1000,"Reconstruction MSE × 1,000",blue,(1.06,2),[1.2,1.4,1.6,1.8,2],".3f",min),
    ("val_Recall@50",100,"Validation Recall@50 (%)",green,(7.5,20),range(8,21,2),".2f",max),
    ("val_NDCG@50",1,"Validation NDCG@50",green,(.028,.085),[.03,.04,.05,.06,.07,.08],".4f",max),
]
fig, axes = plt.subplots(2,2,figsize=(14,7.7))
fig.subplots_adjust(left=.071,right=.986,top=.967,bottom=.102,wspace=.205,hspace=.38)
x = list(range(len(beta)))
selected = beta.index(selection["beta"])
for i,(ax,(key,scale,label,color,limits,ticks,fmt,fn)) in enumerate(zip(axes.flat,panels)):
    y = [float(row[key])*scale for row in rows]
    k = y.index(fn(y))
    print(key, "best beta", beta[k], "values", [format(v,fmt) for v in y])
    ax.axvspan(selected-.38,selected+.38,color=green,alpha=.09,lw=0,zorder=0)
    ax.set(xlim=(-.47,len(x)-.53),ylim=limits,yticks=list(ticks))
    ax.set_ylabel(label,labelpad=9)
    ax.set_xticks(x,[f"{b:g}" for b in beta])
    ax.tick_params(pad=8)
    ax.get_xticklabels()[selected].set(color=green,weight="bold")
    if i>=2:
        ax.set_xlabel("Commitment β",labelpad=10)
    ax.grid(axis="y")
    ax.plot(x,y,"o-",color=color,lw=2.5,ms=8,mec="white",mew=1.4)
    ax.plot(k,y[k],"o",ms=9,mfc="white",mec=color,mew=2.5)
    for j,v in enumerate(y):
        below = (i<2 and j==k) or (i==0 and j==8) or (i==1 and j==1) or (i>=2 and j in (0,8,9))
        ax.annotate(format(v,fmt),(j,v),xytext=(-11 if (i==1 and j==1) or (i>=2 and j==8) else 0,-13 if below else 10),
                    textcoords="offset points",ha="center",va="top" if below else "bottom",
                    fontsize=10.5,weight="bold" if j==k else "normal",color=color if j==k else ink)
fig.savefig(out/"04_commitment_beta.png",dpi=240,facecolor="white")
plt.close(fig)

