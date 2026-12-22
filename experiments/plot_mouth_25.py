"""Plot measured physical gaps during the natural second-ground episodes."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from verify_mouth_25 import OUT,read

fig,axes=plt.subplots(2,1,figsize=(10,6.3),layout="constrained")
for s,ax in zip((4,5),axes):
    folder=OUT/f"PG_{s}_original_existing_L12_natural"
    rows=read(folder/"trajectory.csv")
    v=np.load(folder/"subtick_geometry.npz")["values"]
    first=next(i for i,r in enumerate(rows) if r["mode"]=="ATERRIZA")
    end=next((i for i in range(first,len(rows)) if rows[i]["mode"]=="DESCANSA"),len(rows))
    idx=np.arange(first*4,end*4,20)
    t=idx*.00005
    ax.plot(t,v[idx,6]*10,color="#22577a",lw=1.6,label="Nearest tip-to-fruit surface")
    ax.plot(t,[float(rows[j//4]["food_distance_xy_pre_cm"])*10 for j in idx],color="#986735",lw=1,label="Body-to-target horizontal distance")
    for key,col,label in (("taste","#d9e5ee","Taste zone"),("feed","#dce8d2","Feeding state")):
        active=np.array([rows[i]["food_index"]=="1" and (rows[i]["taste_zone_pre"]=="1" if key=="taste" else rows[i]["mode"]=="COME") for i in range(first,end)])
        changes=np.diff(np.r_[0,active.astype(int),0])
        for j,(lo,hi) in enumerate(zip(np.where(changes==1)[0],np.where(changes==-1)[0])):
            ax.axvspan((first+lo)*.0002,(first+hi)*.0002,color=col,alpha=.7,label=label if j==0 else None)
    ax.axhline(0,color="#444",ls=":",lw=1)
    ax.set(title=f"Seed {s} · second target, from landing onset",ylabel="Distance (mm)")
    ax.legend(frameon=False,fontsize=8,ncol=2)
axes[-1].set_xlabel("Trial time (s)")
fig.savefig(OUT/"physical_gap.png",dpi=155)
