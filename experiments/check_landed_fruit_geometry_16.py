"""Independently verify same-time geometry at the native full-pose sample rate."""
import csv
import json
from pathlib import Path

import mujoco
import numpy as np

root=Path(__file__).resolve().parents[1]
out=root/"reports/landed-fruit-feeding-16"
cases=json.loads((root/"reports/landed-fruit-feeding-15/approach.json").read_text())
model=mujoco.MjModel.from_binary_path(str(root/"reports/landed-fruit-feeding-13/model/landed_fly_apple.mjb"))
fruit=model.geom("giant_apple").id
rows=[]
for case in cases:
    path=root/case["raw"]
    with (path/"mouth_diagnostics.csv").open() as f:
        mouth=list(csv.DictReader(f))
    with (path/"qpos_100hz.csv").open() as f:
        for pose in csv.DictReader(f):
            data=mujoco.MjData(model)
            data.qpos[:]=json.loads(pose["full_qpos_json"])
            mujoco.mj_kinematics(model,data)
            tick=round(float(pose["elapsed_s"])*5000)
            for side in ("left","right"):
                gid=model.geom(f"walker/labrum_{side}_lower_collision").id
                line=np.zeros(6)
                gap=mujoco.mj_geomDistance(model,data,gid,fruit,1e6,line)
                relative=(data.geom_xpos[gid]-data.geom_xpos[fruit])*10
                error=None if tick==0 else abs(gap-float(mouth[tick-1][side+"_distal_gap_cm"]))*10
                rows.append(dict(brain=case["brain"],arm=case["arm"],side=side,elapsed_ms=tick/5,
                                 aligned_ms=round(tick/5-case["first_extension_logged_ms"]+0.2,4),
                                 x_mm=relative[0],y_mm=relative[1],z_mm=relative[2],
                                 surface_gap_mm=10*gap,abs_vs_logged_mm=error))
with (out/"geometry_check.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
print("max_abs_mm",max(row["abs_vs_logged_mm"] or 0 for row in rows))
for row in rows:
    if row["side"]=="left" and row["elapsed_ms"] in (10,90):print(row)
