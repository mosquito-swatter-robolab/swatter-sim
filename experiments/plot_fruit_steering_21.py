"""Plot first-flight distances from the verified experiment 21 raw traces."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from verify_fruit_steering_21 import DT, OUT, ROOT, read

fig, axes = plt.subplots(2,2,figsize=(10,6.5),sharex=True,sharey=True,layout="constrained")
for trial in read(OUT/"results.csv"):
    folder=ROOT/trial["raw"]
    arm,seed,layout,_=folder.name.split("_")
    ax=axes[int(seed)-2, int(layout=="mirror")]
    rows=read(folder/"trajectory.csv")
    first=round(float(trial["flight_start_label"])/DT) if trial["flight_start_label"] else len(rows)
    end=round(float(trial["flight_end_exclusive"])/DT)
    flight=rows[first:end]
    if flight:
        segment=flight[::40]+[flight[-1]]
        color="#256c9b" if arm=="PG" else "#944a37"
        ax.plot([float(r["t"])+DT for r in segment],[float(r["distance_cm"]) for r in segment],
                c=color,label="Gain 240" if arm=="PG" else "Gain 1",lw=1.8)
        if trial["entry_12s_label"]:
            ax.scatter(float(trial["entry_12s_label"])+DT,2,s=25,color=color,zorder=3)
    ax.set_title(f"{'Selection' if seed=='2' else 'Held out'} seed {seed} · {layout}")
for ax in axes.flat:
    ax.axhline(2,color="#555555",ls="--",lw=1)
    ax.axvline(8,color="#999999",ls=":",lw=1)
    ax.grid(alpha=.15)
    ax.set_xlim(right=12)
    ax.set_ylim(bottom=0)
for ax in axes[:,0]: ax.set_ylabel("3D distance to fruit (cm)")
for ax in axes[-1]: ax.set_xlabel("Time since trial start (s)")
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc="outside lower center",ncol=2,frameon=False)
fig.savefig(OUT/"distance.png",dpi=150)
