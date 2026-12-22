"""Draw the world XY projection of compiled-value banana centerlines and flight paths."""
from verify_fruit_steering_19 import OUT, MIRROR, read
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from bedroom_public_scene import _add_banana

class Geometry:
    def __init__(self): self.segments=[]
    def add(self,kind,**attrs):self.segments.append((np.array(attrs["fromto"]).reshape(2,3)[:,:2],attrs["size"][0]))
geometry=Geometry()
_add_banana(geometry,*MIRROR)
origin=np.array(MIRROR[:2])
axis=np.array([np.cos(.9256637402090376),np.sin(.9256637402090376)])
reflection=2*np.outer(axis,axis)-np.eye(2)
fig,axs=plt.subplots(2,2,figsize=(9,7),sharex=True,sharey=True,layout="constrained")
for seed in (0,1):
    for j,suffix in enumerate(("","_reflected")):
        ax=axs[seed,j]
        path=OUT/f"PA_{seed}_mirror{suffix}"/"trajectory.csv"
        patches=[]
        for points,radius in geometry.segments:
            points=points-origin
            if j:points=points@reflection.T
            a,b=points
            normal=np.array([a[1]-b[1],b[0]-a[0]])/np.linalg.norm(b-a)*radius
            patches.extend([Polygon([a+normal,b+normal,b-normal,a-normal]),Circle(a,radius),Circle(b,radius)])
        ax.add_collection(PatchCollection(patches,facecolor="#dcb75b",edgecolor="none"))
        ax.add_patch(Circle((0,0),2,fill=False,color="#6e6553",ls="--"))
        ax.scatter(0,0,marker="*",color="#603b00",zorder=3)
        rows=read(path)
        leg=[]
        for r in rows:
            if r["mode"]=="VUELA":leg.append(r)
            elif leg:break
        pts=np.array([[float(r["x"]),float(r["y"])] for r in leg])-origin
        ax.plot(pts[::10,0],pts[::10,1],color="#145d80",lw=1.7)
        ax.scatter(*pts[-1],color="#145d80",s=20)
        ax.set(title=f"Seed {seed} | "+("reflected fruit" if j else "fixed fruit orientation"),aspect="equal",
               xlim=(-4,7),ylim=(-4,7),xlabel="x relative to target (cm)",ylabel="y relative to target (cm)")
        ax.grid(alpha=.16)
fig.suptitle("First flight approach and fruit collision geometry (top view)")
fig.savefig(OUT/"fruit_geometry_paths.png",dpi=155)
