"""LLM-in-the-loop fly steering smoke: a local model sets the flight yaw rate every DECISION_S of simulated time."""
import argparse
import csv
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/"reports/upstream-odor-navigation/src"
parser=argparse.ArgumentParser()
parser.add_argument("seed",type=int)
parser.add_argument("layout",choices=("original","mirror"))
parser.add_argument("--model",default="local/DeepSeek-V4.1-Flash-1017")
parser.add_argument("--decision-s",type=float,default=0.25)
parser.add_argument("--max-calls",type=int,default=12)
parser.add_argument("--timeout-s",type=float,default=60.0)
parser.add_argument("--steps",type=int,default=40000)
parser.add_argument("--tag",default="smoke")
args=parser.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
out=ROOT/"reports/llm-fly-control-01"/f"{args.tag}_{args.seed}_{args.layout}"
out.mkdir(parents=True,exist_ok=False)
sys.path[:0]=[str(SRC),str(ROOT/"tools")]
sys.path.append(str(ROOT/".venv/Lib/site-packages"))
import tensorflow.python.framework.type_spec as legacy
sys.modules.setdefault("tensorflow.python.framework.type_spec_registry",legacy)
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
OPENCODE=shutil.which("opencode")
old_giro=vida.Cerebro.giro_cerebral
old_init=vida.Cerebro.__init__
old_step=env.Cuerpo.paso
def init(self):
    old_init(self)
    if args.seed: self.sim.rng=np.random.default_rng(args.seed)
vida.Cerebro.__init__=init

class Horizon(Exception): pass

PROMPT=("You steer a flying fruit fly toward a fruit. Reply with ONLY one JSON object, no prose, no code fence: "
        '{{"yaw_rate_rad_s": <number between -2.5 and 2.5>}}. Positive turns left (counter-clockwise), negative turns right. '
        "The command is held until your next decision {dt} s of simulated time later. "
        "Observation: time {t:.2f} s; fruit bearing {b:+.1f} deg (positive = fruit is to the left of the nose); "
        "fruit distance {d:.1f} cm; current yaw rate command {c:+.2f} rad/s. Goal: reach within 2 cm of the fruit.")

state={"next":0.0,"cmd":0.0,"calls":0}
calls=csv.writer((out/"llm_calls.csv").open("w",newline="",encoding="utf-8"))
calls.writerow(("sim_t","bearing_deg","dist_cm","prev_cmd","latency_s","status","cmd","raw"))

def ask(prompt):
    s=time.time()
    try:
        p=subprocess.run([OPENCODE,"run","--standalone","--archived","--auto","-m",args.model,prompt],
                         capture_output=True,text=True,encoding="utf-8",stdin=subprocess.DEVNULL,timeout=args.timeout_s)
    except subprocess.TimeoutExpired:
        return time.time()-s,"timeout",None,""
    dt=time.time()-s
    if p.returncode!=0: return dt,"rc%d"%p.returncode,None,(p.stderr or "")[-200:]
    for m in reversed(re.findall(r"\{[^{}]*\}",p.stdout)):
        try:
            v=float(json.loads(m)["yaw_rate_rad_s"])
        except Exception: continue
        if math.isfinite(v): return dt,"ok",float(np.clip(v,-2.5,2.5)),m
    return dt,"parse_fail",None,p.stdout[-200:]

def giro(self,K):
    ctx=inspect.currentframe().f_back.f_locals
    if ctx.get("modo")!="VUELA" or K!=vida.K_GIRO_AIRE:
        return old_giro(self,K)
    t=ctx["t"]
    if t>=state["next"]:
        if state["calls"]>=args.max_calls: raise Horizon()
        p,yaw=ctx["p"],ctx["yaw"]; src=vida.FOODS[ctx["j"]]
        bearing=math.degrees(vida.ang_norm(math.atan2(src[1]-p[1],src[0]-p[0])-yaw))
        dist=float(np.linalg.norm(p[:2]-src))
        lat,status,cmd,raw=ask(PROMPT.format(dt=args.decision_s,t=t,b=bearing,d=dist,c=state["cmd"]))
        if cmd is not None: state["cmd"]=cmd
        calls.writerow((round(t,4),round(bearing,2),round(dist,2),state["cmd"] if cmd is None else "",round(lat,2),status,"" if cmd is None else cmd,raw.replace("\n"," ")))
        sys.stdout.write(f"t={t:.2f} b={bearing:+.1f} d={dist:.1f} -> {status} {cmd} ({lat:.1f}s)\n"); sys.stdout.flush()
        state["calls"]+=1; state["next"]=t+args.decision_s
    return state["cmd"]

with (out/"trajectory.csv").open("w",newline="") as ft:
    tr=csv.writer(ft)
    tr.writerow(("t","x","y","z","yaw","mode","distance_cm","yaw_cmd"))
    def step(self,ctrl):
        ctx=inspect.currentframe().f_back.f_locals
        result=old_step(self,ctrl)
        p,_=self.pose()
        tr.writerow((ctx["t"],*p,self.heading(),ctx["modo"],np.linalg.norm(p-target),state["cmd"] if ctx["modo"]=="VUELA" else ""))
        if ctx["i"]==args.steps-1: raise Horizon()
        return result
    vida.Cerebro.giro_cerebral=giro
    env.Cuerpo.paso=step
    sys.argv=[str(SRC/"vida_de_mosca.py"),"--rapido"]
    try: vida.main()
    except Horizon: pass
print("done",state)
