"""Recover full state at the first target-flight sensory update; verify archived trajectory prefix."""
import argparse
import csv
import inspect
import itertools
import json
import math
import os
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/"reports/upstream-odor-navigation/src"
sys.path[:0]=[str(SRC),str(ROOT/"tools")]
sys.path.append(str(ROOT/".venv/Lib/site-packages"))
import tensorflow.python.framework.type_spec as legacy
sys.modules.setdefault("tensorflow.python.framework.type_spec_registry",legacy)
import mundo_abierto_env as env
import vida_de_mosca as vida
import bedroom_public_scene as scene

parser=argparse.ArgumentParser();parser.add_argument("seed",type=int);parser.add_argument("layout");args=parser.parse_args()
sys.stdout.reconfigure(encoding="utf8")
base=ROOT/f"reports/fruit-steering-18/PA_{args.seed}_{args.layout}"
out=ROOT/f"reports/fruit-steering-19/start_states/seed{args.seed}_{args.layout}"
out.mkdir(parents=True,exist_ok=False)
os.chdir(base)
target=(24.,-5.,.1) if args.layout=="original" else (-4.301468691314175,16.298335621430617,.1)
vida.FOODS[1]=np.array(target[:2]);scene._BANANA_LOCAL_CM=target;scene.install_scene(env)
old_init=vida.Cerebro.__init__;old_brain=vida.Cerebro.paso_ms;old_step=env.Cuerpo.paso
def init(self):
    old_init(self)
    if args.seed:self.sim.rng=np.random.default_rng(args.seed)
vida.Cerebro.__init__=init
class AtStart(Exception): pass

with (base/"trajectory.csv").open() as f:
    reference=csv.DictReader(f)
    def step(self,ctrl):
        ctx=inspect.currentframe().f_back.f_locals
        old_step(self,ctrl)
        row=next(reference);p,_=self.pose()
        assert tuple(map(float,(row[k] for k in ("t","x","y","z","yaw"))))==(ctx["t"],*p,self.heading()) and row["mode"]==ctx["modo"]
    def brain(self,estim,tacto=None):
        ctx=inspect.currentframe().f_back.f_locals
        if ctx.get("modo")=="VUELA" and ctx["j"]==1 and "orn_L" in estim:
            body=ctx["cuerpo"];p,q=body.pose();w,x,y,z=q
            angles=np.degrees([math.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),
                               math.asin(np.clip(2*(w*y-z*x),-1,1)),body.heading()]).tolist()
            sim=body.physics.data
            np.savez(out/"state.npz",qpos=sim.qpos.copy(),qvel=sim.qvel.copy(),ctrl=sim.ctrl.copy())
            (out/"pose.json").write_text(json.dumps(dict(t=ctx["t"],verified_prefix_ticks=ctx["i"],
                position_cm=p.tolist(),quat_wxyz=q.tolist(),roll_pitch_yaw_deg=angles),indent=2))
            raise AtStart()
        return old_brain(self,estim,tacto)
    env.Cuerpo.paso=step
    env.Cuerpo.render=lambda *a,**kw:np.zeros((1,1,3),dtype=np.uint8)
    vida.Cerebro.paso_ms=brain
    sys.argv=[str(SRC/"vida_de_mosca.py"),"--rapido"]
    try: vida.main()
    except AtStart:pass
