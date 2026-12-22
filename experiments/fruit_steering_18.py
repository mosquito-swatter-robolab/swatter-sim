"""Paired fruit navigation with virtual lateral samples during target flight."""
import argparse
import csv
import inspect
import os
from pathlib import Path
import sys
import shutil

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/"reports/upstream-odor-navigation/src"
parser=argparse.ArgumentParser()
parser.add_argument("mode",choices=("AA","AP","PA","PP"))
parser.add_argument("seed",type=int)
parser.add_argument("layout",choices=("original","mirror"))
args=parser.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
out=ROOT/"reports/fruit-steering-18"/f"{args.mode}_{args.seed}_{args.layout}"
out.mkdir(parents=True,exist_ok=False)
sys.path[:0]=[str(SRC),str(ROOT/"tools")]
sys.path.append(str(ROOT/".venv/Lib/site-packages"))
import tensorflow.python.framework.type_spec as legacy
sys.modules.setdefault("tensorflow.python.framework.type_spec_registry",legacy)
import imageio.v2 as imageio
import numpy as np
import mundo_abierto_env as env
import vida_de_mosca as vida
from bedroom_public_scene import install_scene

import bedroom_public_scene as scene
target=np.array([24.,-5.,.1] if args.layout=="original" else [-4.301468691314175,16.298335621430617,.1])
vida.FOODS[1]=target[:2].copy()
scene._BANANA_LOCAL_CM=tuple(target)
install_scene(env)
(out/"data").mkdir()
for name in ("brain.npz","neurons.parquet","neuron_neuropil_out.parquet"):
    (out/"data"/name).hardlink_to(ROOT/"reports/upstream-odor-navigation/data"/name)
os.chdir(out)
old_brain=vida.Cerebro.paso_ms
old_step=env.Cuerpo.paso
old_render=env.Cuerpo.render
old_init=vida.Cerebro.__init__
def init(self):
    old_init(self)
    if args.seed: self.sim.rng=np.random.default_rng(args.seed)
vida.Cerebro.__init__=init

class Horizon(Exception): pass

with (out/"trajectory.csv").open("w",newline="") as ft,(out/"orn.csv").open("w",newline="") as fo, imageio.get_writer(out/"review.mp4",fps=25,codec="h264_nvenc",ffmpeg_params=["-pix_fmt","yuv420p"]) as writer:
    tr=csv.writer(ft); odor=csv.writer(fo)
    tr.writerow(("t","x","y","z","yaw","mode","distance_cm","yaw_cmd"))
    odor.writerow(("t","orig_L","orig_R","sent_L","sent_R","x","y","yaw","lambda_cm","scale_hz","a_mean","a_contrast","p_mean","p_contrast","target_x","target_y"))
    def brain(self,estim,tacto=None):
        ctx=inspect.currentframe().f_back.f_locals
        if ctx.get("modo")=="VUELA" and ctx["j"]==1 and "orn_L" in estim:
            p,yaw=ctx["p"],ctx["yaw"]
            source=vida.FOODS[1]
            side=np.array([-np.sin(yaw),np.cos(yaw)])*0.03
            supplied=dict(estim)
            al,ar=estim["orn_L"],estim["orn_R"]
            pl,pr=[ctx["esc"]*np.exp(-np.linalg.norm(p[:2]+offset-source)/ctx["lam"]) for offset in (side,-side)]
            am,ac=(al+ar)/2,(al-ar)/(al+ar)
            pm,pc=(pl+pr)/2,(pl-pr)/(pl+pr)
            mean=am if args.mode[0]=="A" else pm
            contrast=ac if args.mode[1]=="A" else pc
            if args.mode=="PP":
                supplied["orn_L"],supplied["orn_R"]=pl,pr
            elif args.mode!="AA":
                supplied["orn_L"],supplied["orn_R"]=mean*(1+contrast),mean*(1-contrast)
            odor.writerow((ctx["t"],al,ar,supplied["orn_L"],supplied["orn_R"],*p[:2],yaw,ctx["lam"],ctx["esc"],am,ac,pm,pc,*source))
            estim=supplied
        return old_brain(self,estim,tacto)
    def step(self,ctrl):
        ctx=inspect.currentframe().f_back.f_locals
        result=old_step(self,ctrl)
        p,_=self.pose()
        tr.writerow((ctx["t"],*p,self.heading(),ctx["modo"],np.linalg.norm(p-target),ctx.get("yaw_cmd","") if ctx["modo"]=="VUELA" else ""))
        if ctx["i"]==39999: raise Horizon()
        return result
    def render(self,camera,w,h):
        frame=old_render(self,"walker/track1" if camera==1 else camera,w,h)
        writer.append_data(frame)
        return frame[:1,:1].copy()
    vida.Cerebro.paso_ms=brain
    env.Cuerpo.paso=step
    env.Cuerpo.render=render
    sys.argv=[str(SRC/"vida_de_mosca.py"),"--rapido"]
    try: vida.main()
    except Horizon: pass
