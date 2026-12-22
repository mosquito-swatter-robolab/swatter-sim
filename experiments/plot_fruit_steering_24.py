"""Plot paired neural responses along each fixed observed physical trajectory."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from verify_fruit_steering_24 import OUT, read

data=json.loads((OUT/"analysis.json").read_text())
fig,axes=plt.subplots(2,1,figsize=(11,6.8),layout="constrained")
for ax,d in zip(axes,data):
    folder=OUT/d["raw"]
    phases=d["phases"]
    flight=next(p for p in phases if p["mode"]=="VUELA")
    ax.axvspan(flight["start_s"],flight["end_s"],color="#dce9f3",label="Target flight")
    for i,e in enumerate(d["episodes"]):
        ax.axvspan(e["start_s"],e["start_s"]+e["duration_s"],color="#eae3c1",label="Taste zone" if i==0 else None)
    for arm,label,color in (("natural","Recorded inputs","#2d5079"),("flight_orn_off","Flight odor removed","#ad5233"),("first_taste_off","First taste removed","#287754")):
        points=read(folder/arm/"rates.csv")[::8]
        ax.plot([float(r["t"]) for r in points],[float(r["proboscis_hz"]) for r in points],label=label,c=color,lw=1.25)
    ax.set(title=f"Seed {d['seed']} · identical recorded body trajectory",ylabel="Motor rate (Hz)",ylim=(0,106),xlim=(0,16.05))
    ax.grid(axis="y",alpha=.2)
axes[0].legend(ncol=3,frameon=False,fontsize=8,loc="upper left")
axes[-1].set_xlabel("Trial time (s)")
fig.savefig(OUT/"neural_history.png",dpi=155)

