"""Plot conservative lower bounds against recorded same-solve separations."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reach_28 import OUT

fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True,constrained_layout=True)
for ax,seed in zip(axes,(0,5)):
    raw=np.load(OUT/f"{seed}_natural.npz")
    bounds=np.load(OUT/f"{seed}_natural_bounds.npz")
    t=(raw["subtick"]-raw["subtick"][0])*.05
    ax.plot(t,raw["observed_gap_mm"],label="Observed gap",color="#333333")
    ax.plot(t,bounds["fixed_mm"],label="Lower bound: mouth joints free",color="#0c678f")
    ax.plot(t[::4],bounds["yaw_only_mm"],label="Lower bound: mouth + yaw free",color="#c35f25")
    ax.axhline(0,color="#666666",lw=.7)
    ax.set(xlabel="Time since second COME onset (ms)",title=f"Seed {seed}",ylim=(-.05,3.2))
axes[0].set_ylabel("Tip to fruit surface (mm)")
axes[1].legend(loc="lower right",fontsize=8)
fig.savefig(OUT/"natural-reach.png",dpi=150)
