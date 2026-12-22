"""Plot target distance over time for the fixed and reflected banana geometries."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from verify_fruit_steering_19 import OUT, read
fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True,sharey=True,layout="constrained")
for seed,ax in enumerate(axes):
    for suffix,label,color in (("","Fixed fruit orientation","#883c48"),("_late","Later descent","#637080"),("_reflected","Reflected fruit orientation","#176ba4")):
        f=OUT/f"PA_{seed}_mirror{suffix}"/"trajectory.csv"
        if not f.is_file():continue
        rows=read(f)
        start=next(i for i,r in enumerate(rows) if r["mode"]=="VUELA")
        samples=rows[start::10]
        ax.plot([float(r["t"]) for r in samples],[float(r["distance_cm"]) for r in samples],color=color,label=label)
        entry=next((r for r in rows[start:] if float(r["distance_cm"])<=2),None)
        if entry:ax.scatter(float(entry["t"]),float(entry["distance_cm"]),color=color,s=23)
    ax.axhline(2,color="black",ls="--",lw=1)
    ax.axvline(8,color="grey",ls=":",lw=1)
    ax.set_title(f"Brain seed {seed}, reversed target")
    ax.set_ylabel("3D distance (cm)");ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=8)
axes[-1].set_xlabel("Elapsed simulation time (s)")
fig.savefig(OUT/"approach.png",dpi=155)
