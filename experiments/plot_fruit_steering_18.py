"""Plot recorded flight paths after the first VUELA tick in world coordinates."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from verify_fruit_steering_18 import OUT, OLD, MIRROR, trajectory

fig,axes=plt.subplots(2,2,figsize=(10,8),layout="constrained",sharex=True,sharey=True)
for ax,(seed,layout) in zip(axes.flat,((0,"original"),(0,"mirror"),(1,"original"),(1,"mirror"))):
    target=MIRROR if layout=="mirror" else (24.,-5.,.1)
    ax.add_patch(Circle(target[:2],2,color="#bb7700",alpha=.19))
    ax.scatter(*target[:2],marker="*",s=110,color="#995e00",label="Fruit center",zorder=4)
    for arm,label,color in (("PA","Angular contrast","#095b9b"),("PP","Antenna contrast","#a73544")):
        folder=OLD if (arm,seed,layout)==("PP",0,"original") else OUT/f"{arm}_{seed}_{layout}"
        rows=trajectory(folder)
        start=next(i for i,r in enumerate(rows) if r[-1]=="VUELA")
        pts=rows[start::20]+[rows[-1]]
        ax.plot([r[1] for r in pts],[r[2] for r in pts],label=label,color=color,lw=1.9)
        ax.scatter(rows[start][1],rows[start][2],marker="o",facecolors="white",edgecolors="black",s=28,zorder=3)
    ax.set_title(f"Brain seed {seed} | {layout} target")
    ax.set_aspect("equal",adjustable="box")
    ax.grid(alpha=.18)
    ax.set_xlabel("World x (cm)")
    ax.set_ylabel("World y (cm)")
fig.suptitle("Flight paths with antenna-derived mean odor intensity",fontsize=15)
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc="outside lower center",ncol=3,frameon=False)
fig.savefig(OUT/"flight_paths.png",dpi=160)
