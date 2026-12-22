"""Representative seed 0 comparison from recorded states, synchronized at first taste."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Circle
import numpy as np
from verify_ground_27 import OUT, ROOT, read


def render():
    results = [d for d in json.loads((OUT/"analysis.json").read_text()) if d["seed"]==0]
    fig, grid = plt.subplots(2,3,figsize=(12,6),constrained_layout=True)
    traces = []
    colors = ["#176795","#ae5528","#1e785b"]
    for col,(d,color) in enumerate(zip(results,colors)):
        folder=ROOT/d["raw"]
        rows=read(folder/"trajectory.csv")
        geo=np.load(folder/"subtick_geometry.npz")["values"]
        meta=json.loads((folder/"geometry.json").read_text())
        target=np.array([24.,-5.])
        top,bottom=grid[:,col]
        title={"control":"Stock control","yaw":"External yaw","height":"Lowered fruit"}[d["arm"]]
        top.set(title=title,xlabel="X from target (cm)",ylabel="Y (cm)",xlim=(-.85,.85),ylim=(-.85,.85),aspect="equal")
        top.add_patch(Circle((0,0),.6,fill=False,linestyle="--",color="0.7"))
        for g in meta["geoms"].values():
            if g["id"] not in meta["capsule_ids"]: continue
            center=np.array(g["pos_cm"][:2])-target
            half=np.array(g["world_matrix"])[:2,2]*g["size_cm"][1]
            top.plot(*np.stack((center-half,center+half)).T,color="#9a874c",lw=3)
        body,=top.plot([],[],"o-",color=color,markevery=[-1],lw=2)
        direction,=top.plot([],[],color="black",lw=2)
        state=top.text(.03,.95,"",transform=top.transAxes,va="top")
        bottom.set(xlabel="Time since first taste (s)",ylabel="3D surface gap (mm)",xlim=(-.10,1.5),ylim=(-.1,5))
        bottom.axhline(0,color="0.65")
        trace,=bottom.plot([],[],color=color)
        xyz=np.array([[float(r[k]) for k in ("x","y","yaw")] for r in rows])
        taste=next(float(r["t"]) for r in rows if r["food_index"]=="1" and r["taste_zone_pre"]=="1" and r["mode"] in ("BUSCA","COME"))
        traces.append((xyz,geo[:,6].copy()*10,rows,body,direction,state,trace,taste))
    fig.suptitle("Seed 0 | second fruit | recorded body path, heading and mouth gap")
    writer=FFMpegWriter(fps=20,codec="libx264",extra_args=["-pix_fmt","yuv420p"])
    with writer.saving(fig,OUT/"representative-seed0.mp4",dpi=100):
        for elapsed in np.linspace(-.1,1.5,100):
            for xyz,gap,rows,body,direction,state,trace,taste in traces:
                start=round((taste-.1)/.0002)
                i=min(len(rows)-1,round((taste+elapsed)/.0002))
                indices=np.r_[np.arange(start,i,10),i]
                # Each logged trajectory position is the end of its control step.
                path=xyz[indices-1,:2]-[24.,-5.]
                p=path[-1]
                yaw=xyz[i-1,2]
                body.set_data(*path.T)
                direction.set_data(*np.stack((p,p+.14*np.array([np.cos(yaw),np.sin(yaw)]))).T)
                state.set_text(f'{rows[i]["mode"]}  {elapsed:+.2f} s')
                trace.set_data(indices*.0002-taste,gap[4*indices])
            writer.grab_frame()
    plt.close(fig)


if __name__=="__main__":
    render()
