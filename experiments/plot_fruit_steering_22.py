"""Show the ordered task milestones for every preregistered trial."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parents[1]/"reports/fruit-steering-22"
with (OUT/"results.csv").open() as f:
    rows=list(csv.DictReader(f))
fig,axes=plt.subplots(1,2,figsize=(12,5.4),layout="constrained",sharex=True)
stages=[("entry_12s_label","2 cm in flight","o","#007893"),("target_landing_s","Landing","v","#936c35"),
        ("ground_search_s","Ground search","s","#536977"),("target_feed_s","Feeding state","D","#983d75"),
        ("target_rest_s","Satiated rest","*","#306945")]
for ax,decay in zip(axes,(12,18)):
    trials=[r for r in rows if int(r["lambda_cm"])==decay]
    for i,r in enumerate(trials):
        ax.hlines(i,0,float(r["duration_s"]),color="#c7cbce",lw=1.2)
        for key,label,marker,color in stages:
            if r[key]: ax.scatter(float(r[key]),i,marker=marker,c=color,s=54,zorder=3)
    labels=[f"Seed {r['seed']} · {'near R' if r['layout']=='original' else 'far L'} · ×{1 if r['arm']=='PP' else 240}" for r in trials]
    ax.set_yticks(range(len(trials)),labels)
    ax.invert_yaxis()
    ax.set_title(f"Air decay length {decay} cm")
    for boundary in (8,12): ax.axvline(boundary,ls=":",color="#aaa",lw=.9)
    ax.set(xlim=(0,16.3),xticks=range(0,17,2),xlabel="Time since trial start (s)")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
handles=[plt.Line2D([],[],marker=m,color=c,ls="",label=l) for _,l,m,c in stages]
fig.legend(handles=handles,loc="outside lower center",ncol=5,frameon=False)
fig.savefig(OUT/"milestones.png",dpi=155)
