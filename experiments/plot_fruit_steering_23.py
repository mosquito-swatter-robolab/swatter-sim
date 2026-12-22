"""Plot independent flight and feeding readouts from the preserved raw trajectories."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from verify_fruit_steering_23 import BASE, OUT, ROOT, read

results=read(OUT/"results.csv")
fig,axs=plt.subplots(2,2,figsize=(11,7),layout="constrained")
styles={"L18":("18 cm baseline","#656565","--"),"M":("Mean restored","#a54926","-"),
        "C":("Contrast restored","#6f4493","-"),"MC":("Both restored","#007773","-"),
        "MC_pre12":("Both + early field restored","#559d53","--"),"L12":("12 cm baseline","#333","dotted")}
for ax,layout in zip(axs[0],("original","mirror")):
    for r in results:
        if r["layout"]!=layout: continue
        label,color,ls=styles[r["condition"]]
        source=read(ROOT/r["raw"]/"trajectory.csv")
        subset=[row for row in source if row["mode"]=="VUELA" and float(row["t"])<min(12.,float(r["flight_end_exclusive"]))]
        if not subset: continue
        sample=subset[::25]+subset[-1:]
        ax.plot([float(s["t"])+.0002 for s in sample],[float(s["distance_cm"]) for s in sample],label=label,color=color,ls=ls)
    ax.axhline(2,color="#888",lw=1)
    ax.set(title=f"Seed 4 · {layout}",xlabel="Trial time (s)",ylabel="First-flight distance (cm)")
axs[0,1].legend(frameon=False,fontsize=8)
for ax,d in zip(axs[1],json.loads((OUT/"feeding.json").read_text())):
    ground=[r for r in read(BASE/d["raw"]/"trajectory.csv") if float(r["t"])>=d["ground_start_s"] and (not d["feed_s"] or float(r["t"])<=d["feed_s"])]
    sample=ground[::10]+ground[-1:]
    ax.plot([float(r["t"]) for r in sample],[float(r["proboscis_hz"]) for r in sample],label="Motor neuron rate",color="#294a7d")
    for i,e in enumerate(d["episodes"]):
        t=e["start_s"]
        end=t+e["duration_s"]
        ax.axvspan(t,end,color="#ecdfba",alpha=.65,label="Taste zone" if i==0 else None)
        ax.hlines(e["threshold_hz"],t,end,color="#934630",lw=2,label="Feeding threshold" if i==0 else None)
    ax.set(title=f"Seed {d['seed']} · ground search, original 12 cm",xlabel="Trial time (s)",ylabel="Rate (Hz)",ylim=(0,140))
axs[1,0].legend(frameon=False,fontsize=8)
fig.savefig(OUT/"flight_and_feeding.png",dpi=155)

