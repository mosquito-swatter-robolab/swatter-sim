"""Draw paired second-fruit ground paths and same-solve surface distances."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from verify_ground_26 import OUT, ROOT, read

results = json.loads((OUT / "analysis.json").read_text())
fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
for row, seed in enumerate((0, 5)):
    path, gap = axes[row]
    target = np.array([24, -5] if seed == 0 else [20, -3])
    colors = ("#176697", "#bb512c")
    for d, color in zip((d for d in results if d["seed"] == seed), colors):
        folder = ROOT / d["raw"]
        rows = read(folder / "trajectory.csv")
        geom = np.load(folder / "subtick_geometry.npz")["values"]
        events = d["events"]
        start = round(events["ground"]["t_s"] / .0002)
        end = round(events["rest"]["t_s"] / .0002) if events["rest"] else len(rows)
        xy = np.array([[float(r["x"]), float(r["y"])] for r in rows[start-1:end]]) - target
        label = f'{d["stop_cm"]:.2f} cm stop'
        path.plot(*xy.T, color=color, linewidth=1.7, label=label)
        e = events["taste"]
        if e:
            p = np.array(e["body_pre_cm"][:2]) - target
            yaw = np.deg2rad(e["yaw_deg"])
            path.plot(*p, marker="o", markerfacecolor="white", color=color)
            path.arrow(*p, .15*np.cos(yaw), .15*np.sin(yaw), width=.009, color=color)
        series = geom[start*4:end*4,6] * 10
        t = np.arange(start*4,end*4) * .00005
        gap.plot(t[::10], series[::10], color=color, linewidth=1, label=label)
        if events["feed"]:
            i = round(events["feed"]["t_s"] / .00005)
            gap.plot(i*.00005,geom[i,6]*10,marker="s",color=color)
    for radius, style in ((.6,"--"),(.35,":")):
        path.add_patch(Circle((0,0),radius,fill=False,color="0.6",ls=style))
    meta = json.loads((folder / "geometry.json").read_text())
    for g in meta["geoms"].values():
        if g["id"] in meta["capsule_ids"]:
            axis=np.array(g["world_matrix"])[:2,2]*g["size_cm"][1]
            center=np.array(g["pos_cm"][:2])-target
            path.plot(*np.array([center-axis,center+axis]).T,color="#87833c",linewidth=3)
    path.set(aspect="equal",title=f"Seed {seed} | body path and heading at first taste",xlabel="Target-relative X (cm)",ylabel="Target-relative Y (cm)")
    gap.set(title=f"Seed {seed} | mouth to fruit surface",xlabel="Simulation time (s)",ylabel="3D gap (mm)")
    gap.axhline(0,color="0.5",linewidth=.7)
    gap.legend()
fig.savefig(OUT / "approach.png",dpi=150)
