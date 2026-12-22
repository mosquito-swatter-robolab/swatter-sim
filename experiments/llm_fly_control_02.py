"""Fly steering, yaw only: a local LLM or a control arm sets the flight yaw rate every DECISION_S of simulated time (VUELA only).

Modes: llm_bd (bearing+distance), llm_odor (left/right ORN Hz only), brain (stock AA), zero, prop_bearing, prop_odor, random."""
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
parser.add_argument("--mode",required=True,choices=("llm_bd","llm_odor","brain","zero","prop_bearing","prop_odor","random"))
parser.add_argument("--k-bearing",type=float,default=3.0)
parser.add_argument("--k-odor",type=float,default=5.0)
parser.add_argument("--model",default="local/DeepSeek-V4.1-Flash-1017")
parser.add_argument("--decision-s",type=float,default=0.25)
parser.add_argument("--max-calls",type=int,default=40)
parser.add_argument("--timeout-s",type=float,default=60.0)
parser.add_argument("--steps",type=int,default=40000)
parser.add_argument("--tag",default="main")
parser.add_argument("--root-name",default="llm-fly-control-02")
args=parser.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
out=ROOT/"reports"/args.root_name/f"{args.mode}_{args.seed}_{args.layout}_{args.tag}"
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
# NO_VIDEO (head request 2026-12-01): this experiment needs no video. Skip rendering and the final mimsave; create videos/final so the stock log/timeline writes at the end succeed.
(out/"videos"/"final").mkdir(parents=True,exist_ok=True)
os.chdir(out)
env.Cuerpo.render=lambda self,*a,**k: np.zeros((2,2,3),np.uint8)
vida.imageio.mimsave=lambda *a,**k: None
OPENCODE=shutil.which("opencode")
old_giro=vida.Cerebro.giro_cerebral
old_init=vida.Cerebro.__init__
old_step=env.Cuerpo.paso
def init(self):
    old_init(self)
    if args.seed: self.sim.rng=np.random.default_rng(args.seed)
vida.Cerebro.__init__=init

class Horizon(Exception): pass

HEAD=("You steer a flying fruit fly toward a fruit. Reply with ONLY one JSON object, no prose, no code fence: "
      '{{"yaw_rate_rad_s": <number between -2.5 and 2.5>}}. Positive turns left (counter-clockwise), negative turns right. '
      "The command is held until your next decision {dt} s of simulated time later. ")
PROMPT_BD=(HEAD+"Observation: time {t:.2f} s; fruit bearing {b:+.1f} deg (positive = fruit is to the left of the nose); "
        "fruit distance {d:.1f} cm; previous yaw rate command {c:+.2f} rad/s. Goal: reach within 2 cm of the fruit.")
PROMPT_ODOR=(HEAD+"You cannot see the fruit; you only smell it. Observation: time {t:.2f} s; left antenna odor {L:.1f} Hz; "
        "right antenna odor {R:.1f} Hz (higher on one side means the odor source is more toward that side; both values grow as you get closer; 0 means no odor); "
        "previous yaw rate command {c:+.2f} rad/s. Goal: reach within 2 cm of the fruit.")

state={"next":0.0,"cmd":0.0,"calls":0}
calls=csv.writer((out/"llm_calls.csv").open("w",newline="",encoding="utf-8"))
calls.writerow(("sim_t","bearing_deg","dist_cm","orn_L_hz","orn_R_hz","prev_cmd","latency_s","status","cmd","applied_cmd","raw"))
prompts=(out/"llm_prompts.jsonl").open("w",encoding="utf-8")
rng_ctl=np.random.default_rng(1000*args.seed+(0 if args.layout=="original" else 1)+12345)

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
    if args.mode=="brain" or ctx.get("modo")!="VUELA" or K!=vida.K_GIRO_AIRE:
        return old_giro(self,K)
    t=ctx["t"]
    if t>=state["next"]:
        if state["calls"]>=args.max_calls: raise Horizon()
        p,yaw=ctx["p"],ctx["yaw"]; src=vida.FOODS[ctx["j"]]
        bearing=math.degrees(vida.ang_norm(math.atan2(src[1]-p[1],src[0]-p[0])-yaw))
        dist=float(np.linalg.norm(p[:2]-src))
        est=ctx.get("estim",{}); L=float(est.get("orn_L",0.0)); R=float(est.get("orn_R",0.0))
        prev=state["cmd"]; lat=0.0; status="ctl"; cmd=None; raw=""
        if args.mode in ("llm_bd","llm_odor"):
            prompt=(PROMPT_BD.format(dt=args.decision_s,t=t,b=bearing,d=dist,c=prev) if args.mode=="llm_bd"
                    else PROMPT_ODOR.format(dt=args.decision_s,t=t,L=L,R=R,c=prev))
            prompts.write(json.dumps({"sim_t":round(t,4),"prompt":prompt},ensure_ascii=False)+chr(10)); prompts.flush()
            lat,status,cmd,raw=ask(prompt)
        elif args.mode=="zero": cmd=0.0
        elif args.mode=="random": cmd=float(rng_ctl.uniform(-2.5,2.5))
        elif args.mode=="prop_bearing": cmd=float(np.clip(args.k_bearing*math.radians(bearing),-2.5,2.5))
        elif args.mode=="prop_odor":
            cmd=float(np.clip(args.k_odor*(L-R)/(L+R),-2.5,2.5)) if L+R>1e-9 else 0.0
        if cmd is not None: state["cmd"]=cmd
        calls.writerow((round(t,4),round(bearing,2),round(dist,2),round(L,3),round(R,3),round(prev,4),round(lat,2),status,"" if cmd is None else cmd,state["cmd"],raw.replace(chr(10)," ")))
        sys.stdout.write(f"t={t:.2f} b={bearing:+.1f} d={dist:.1f} L={L:.1f} R={R:.1f} prev={prev:+.2f} -> {status} {cmd} ({lat:.1f}s)"+chr(10)); sys.stdout.flush()
        state["calls"]+=1
        if status not in ("ctl","ok"): state["fail"]=state.get("fail",0)+1
        state["next"]=t+args.decision_s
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
prompts.close()
print("done",state)
