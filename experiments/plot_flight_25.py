"""Display all four cells per seed and target, using one distance scale."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT=Path(__file__).resolve().parents[1]/"reports/fruit-steering-25"
with (OUT/"flight_results.csv").open() as f: rows=list(csv.DictReader(f))
fig,axes=plt.subplots(2,2,figsize=(8.9,6.8),layout="constrained")
vmax=max(float(r["min_12s_cm"]) for r in rows if r["min_12s_cm"])
cmap=plt.get_cmap("cividis")
for ax,(seed,layout) in zip(axes.flat,[(s,l) for s in ("6","7") for l in ("original","mirror")]):
    mat=np.full((2,2),np.nan)
    for r in rows:
        if (r["seed"],r["layout"])!=(seed,layout):continue
        i,j=[("18","12").index(r[k]) for k in ("mean_source_cm","contrast_source_cm")]
        if r["min_12s_cm"]:
            val=float(r["min_12s_cm"])
            mat[i,j]=val
            time=f"{float(r['entry_12s_label']):.4f} s" if r["entry_12s_label"] else "No entry"
            ax.text(j,i,f"{val:.3f} cm\n{time}",ha="center",va="center",color="white" if val/vmax<.55 else "#171717")
        else:ax.text(j,i,"No flight",ha="center",va="center")
    im=ax.imshow(mat,vmin=0,vmax=vmax,cmap=cmap)
    ax.set(title=f"Seed {seed} · {layout}",xlabel="Contrast source (cm)",ylabel="Mean source (cm)",
           xticks=[0,1],xticklabels=["18","12"],yticks=[0,1],yticklabels=["18","12"])
fig.colorbar(im,ax=axes,shrink=.8,label="Minimum first-flight distance by 12 s (cm)")
fig.savefig(OUT/"flight_cells.png",dpi=155)
