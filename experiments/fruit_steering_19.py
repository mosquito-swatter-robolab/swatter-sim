"""Paired fruit navigation with virtual lateral samples during target flight."""
from contextlib import nullcontext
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
parser.add_argument("mode",choices=("AA","AP","PA","PP","PG"))
parser.add_argument("seed",type=int)
parser.add_argument("layout",choices=("original","mirror"))
parser.add_argument("--late-descent",action="store_true")
parser.add_argument("--banana-audit",choices=("existing","reflected"))
parser.add_argument("--experiment",type=int,choices=(19,20,21,22,23,24,25,26,27),default=19)
parser.add_argument("--decay",type=int,choices=(12,18))
parser.add_argument("--restore",choices=("M","C","MC"))
parser.add_argument("--preflight12",action="store_true")
parser.add_argument("--mouth-audit",choices=("natural","flight_orn_off"))
parser.add_argument("--ground-stop",type=float,choices=(.35,.6))
parser.add_argument("--axis",choices=("yaw","height"))
args=parser.parse_args()
if (args.experiment==27) != bool(args.axis) or (args.axis and args.ground_stop!=.6):
    parser.error("Experiment 27 requires a single axis and the stock .60 cm stop.")
if args.experiment in (26,27):
    if (args.ground_stop is None or (args.seed,args.mode) not in ((0,"AA"),(5,"PG")) or args.layout!="original" or args.banana_audit!="existing" or args.mouth_audit!="natural" or args.decay!=12 or args.restore or args.late_descent):
        parser.error("Experiment 26 requires the specified paired ground condition.")
elif args.ground_stop is not None: parser.error("--ground-stop is for experiment 26.")
if args.mouth_audit and args.experiment not in (25,26,27): parser.error("Mouth audit requires experiment 25.")
if args.experiment==25:
    if args.mouth_audit:
        valid=args.seed in (4,5) and args.layout=="original" and args.decay==12 and not args.restore and (args.mouth_audit=="natural" or args.seed==4)
    else:
        valid=args.seed in (6,7) and args.decay==18
    if not valid or args.mode!="PG": parser.error("Condition is outside the experiment 25 plan.")
if args.experiment==24 and (args.layout!="original" or args.mode!="PG" or args.decay!=12):
    parser.error("Experiment 24 uses the original target and the 12 cm PG condition.")
if args.preflight12 and (args.experiment!=23 or args.restore!="MC"):
    parser.error("Preflight comparison requires experiment 23 MC.")
if args.experiment==23 and (args.seed!=4 or args.mode!="PG" or args.decay!=18 or not args.restore):
    parser.error("Experiment 23 requires seed 4 and a frozen 18 cm field.")
if args.restore and args.experiment not in (23,25):
    parser.error("--restore requires experiment 23.")
if args.experiment in (22,23,24,25,26,27):
    if (args.experiment not in (25,26,27) and args.seed not in (4,5)) or (args.experiment not in (26,27) and args.mode not in ("PG","PP")) or args.decay is None or args.late_descent or args.banana_audit!=("existing" if args.layout=="original" else "reflected"):
        parser.error("Experiment 22 requires its preregistered conditions.")
elif args.decay is not None:
    parser.error("--decay is reserved for experiment 22.")
if args.experiment==20 and (args.seed!=2 or args.mode not in ("PA","PP") or args.late_descent or
        args.banana_audit!=("existing" if args.layout=="original" else "reflected")):
    parser.error("Experiment 20 uses frozen seed 2 and matched fruit geometry.")
if args.mode=="PG" and args.experiment not in (21,22,23,24,25,26,27):
    parser.error("PG is reserved for experiment 21.")
if args.experiment==21 and (args.seed not in (2,3) or args.mode not in ("PG","PP") or args.late_descent or
        args.banana_audit!=("existing" if args.layout=="original" else "reflected")):
    parser.error("Experiment 21 requires paired fruit geometry and frozen gain.")
assert not (args.late_descent and args.banana_audit)
sys.stdout.reconfigure(encoding="utf-8")
out=ROOT/f"reports/fruit-steering-{args.experiment}"/f"{args.mode}_{args.seed}_{args.layout}"
if args.late_descent: out=out.with_name(out.name+"_late")
if args.banana_audit: out=out.with_name(out.name+"_"+args.banana_audit)
if args.experiment in (22,23,24,25,26,27): out=out.with_name(out.name+f"_L{args.decay}")
if args.restore: out=out.with_name(out.name+"_"+args.restore)
if args.preflight12: out=out.with_name(out.name+"_pre12")
if args.mouth_audit: out=out.with_name(out.name+"_"+args.mouth_audit)
if args.experiment in (26,27): out=out.with_name(out.name+f"_stop{args.ground_stop:.2f}")
if args.experiment==26 and os.environ.get("FRUIT26_OUT"):
    out=Path(os.environ["FRUIT26_OUT"]).resolve()/out.name
if args.axis:
    out=Path(os.environ.get("FRUIT27_OUT",out.parent)).resolve()/(out.name+"_"+args.axis)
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
if args.experiment in (22,23,24,25,26,27):
    target=np.array([20.,-3.,.1] if args.layout=="original" else [-7.,20.,.1])
    vida.LAMBDA_AIRE=12 if args.preflight12 else args.decay
if args.experiment in (26,27) and args.seed==0: target=np.array([24.,-5.,.1])
vida.FOODS[1]=target[:2].copy()
scene._BANANA_LOCAL_CM=tuple(target)
if args.banana_audit=="reflected":
    old_add=scene._add_banana
    axis=np.array([np.cos(.9256637402090376),np.sin(.9256637402090376)])
    reflection=2*np.outer(axis,axis)-np.eye(2)
    def reflected(world,x,y,z):
        class ReflectedWorld:
            def add(self,kind,**attrs):
                points=np.asarray(attrs["fromto"],float).reshape(2,3)
                points[:,:2]=(points[:,:2]-[x,y])@reflection.T+[x,y]
                attrs["fromto"]=tuple(points.ravel())
                return world.add(kind,**attrs)
        return old_add(ReflectedWorld(),x,y,z)
    scene._add_banana=reflected
if args.axis:
    from ground_axes_27 import apply
    apply(args.axis,scene,vida,out)
install_scene(env)
if args.experiment==26 and args.ground_stop==.35:
    import difflib
    old=inspect.getsource(vida.main)
    gate='camina = cb.tasa("patas") > UMBRAL_PATAS and not en_comida'
    assert old.count(gate)==1
    new=old.replace(gate,gate.replace("not en_comida","(not en_comida or (j==1 and d_food>=0.35))"))
    (out/"policy.diff").write_text("".join(difflib.unified_diff(old.splitlines(True),new.splitlines(True))),encoding="utf8")
    exec(compile(new,str(SRC/"vida_de_mosca.py"),"exec"),vars(vida))
if args.late_descent:
    # Keep speed selection, odor gates and landing transition unchanged. Only
    # postpone the downward reference on ticks where the old policy would descend.
    import difflib
    from hashlib import sha256
    old=inspect.getsource(vida.main)
    gate="            if cerca:\n                z_rate = -1.6"
    assert old.count(gate)==1
    new=old.replace(gate,gate.replace("if cerca:","if cerca and d_food < 2.0:"))
    patch="".join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile="original",tofile="descent2"))
    (out/"policy.diff").write_text(patch,encoding="utf8")
    (out/"policy_hashes.txt").write_text(sha256(old.encode()).hexdigest()+"\n"+sha256(new.encode()).hexdigest())
    exec(compile(new,str(SRC/"vida_de_mosca.py"),"exec"),vars(vida))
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

with (out/"trajectory.csv").open("w",newline="") as ft,(out/"orn.csv").open("w",newline="") as fo, (nullcontext() if args.experiment in (22,23,24,25,26,27) else imageio.get_writer(out/"review.mp4",fps=25,codec="h264_nvenc",ffmpeg_params=["-pix_fmt","yuv420p"])) as writer:
    tr=csv.writer(ft); odor=csv.writer(fo)
    extra=("food_index","hunger","food_distance_xy_pre_cm","taste_zone_pre","proboscis_hz","meals","extension") if args.experiment in (22,23,24,25,26,27) else ()
    tr.writerow(("t","x","y","z","yaw","mode","distance_cm","yaw_cmd",*extra))
    odor.writerow(("t","orig_L","orig_R","sent_L","sent_R","x","y","yaw","lambda_cm","scale_hz","a_mean","a_contrast","p_mean","p_contrast","target_x","target_y"))
    neural_record=None
    distal=None
    if args.experiment==24:
        import json
        from fruit_distal_record_24 import DistalRecorder
        distal=DistalRecorder(out)
        neural_record=(out/"neural.jsonl").open("w",encoding="utf8")
    if args.mouth_audit:
        from fruit_mouth_audit_25 import MouthAudit
        distal=MouthAudit(out)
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
            if args.mode=="PG": contrast=float(np.clip(240*pc,-.6,.6))
            if args.restore:
                l12,r12=[ctx["esc"]*np.exp(-np.linalg.norm(p[:2]+offset-source)/12.) for offset in (side,-side)]
                if "M" in args.restore: mean=(l12+r12)/2
                if "C" in args.restore: contrast=float(np.clip(240*(l12-r12)/(l12+r12),-.6,.6))
            if args.mode=="PP":
                supplied["orn_L"],supplied["orn_R"]=pl,pr
            elif args.mode!="AA":
                supplied["orn_L"],supplied["orn_R"]=mean*(1+contrast),mean*(1-contrast)
            if args.mouth_audit=="flight_orn_off":
                supplied["orn_L"]=supplied["orn_R"]=float(np.nextafter(0.,1.))
            odor.writerow((ctx["t"],al,ar,supplied["orn_L"],supplied["orn_R"],*p[:2],yaw,ctx["lam"],ctx["esc"],am,ac,pm,pc,*source))
            estim=supplied
        answer=old_brain(self,estim,tacto)
        if neural_record and "modo" in ctx:
            row=dict(t=ctx["t"],mode=ctx["modo"],food=int(ctx["j"]),inputs=list(estim.items()),
                     touch=None if tacto is None else np.asarray(tacto).tolist(),rate=self.tasa("probóscide"))
            neural_record.write(json.dumps(row)+"\n")
        return answer
    policy_file=(out/"policy.csv").open("w",newline="") if args.restore else None
    if policy_file:
        policy=csv.writer(policy_file)
        policy.writerow(("t","center_conc","food_xy_cm","dn_hz","near","speed","z_rate","yaw_cmd"))
    ground_file=(out/"ground_commands.csv").open("w",newline="") if args.experiment in (26,27) else None
    if ground_file:
        ground_writer=csv.writer(ground_file)
        ground_writer.writerow(("t","xy_cm","bearing_rad","leg_hz","in_taste","walk","speed","yaw_rate"))
    geometry_ids=None
    contact_log=None
    if args.banana_audit:
        contact_log=(out/"banana_contacts.csv").open("w",newline="")
        contact_writer=csv.writer(contact_log)
        contact_writer.writerow(("post_s","banana_geom","fly_geom","dist_cm","mode"))
    def step(self,ctrl):
        global geometry_ids
        ctx=inspect.currentframe().f_back.f_locals
        if args.late_descent and ctx.get("modo")=="VUELA" and ctx.get("cerca") and 2<=ctx["d_food"]<3 and ctx.get("z_rate") != -1.6 and not getattr(step,"changed",False):
            import json
            (out/"first_descent_change.json").write_text(json.dumps({k:float(ctx[k]) for k in ("t","d_food","speed","z_rate","yaw_cmd")},indent=2))
            step.changed=True
        if policy_file and ctx.get("modo") in ("VUELA","ATERRIZA") and "cerca" in ctx and ctx.get("j")==1 and (ctx["modo"]=="VUELA" or ctx["t_modo"]==ctx["t"]):
            policy.writerow((ctx["t"],ctx["c"],ctx["d_food"],ctx["cb"].tasa("DN_olor"),int(ctx["cerca"]),ctx["speed"],ctx["z_rate"],ctx["yaw_cmd"]))
        if args.preflight12 and ctx.get("modo")=="VUELA" and vida.LAMBDA_AIRE==12:
            vida.LAMBDA_AIRE=18
            (out/"field_switch_s.txt").write_text(str(ctx["t"]+.0002))
        if ground_file and ctx.get("j")==1 and ctx["i"]%env.WALK_EVERY==0 and getattr(step,"previous_mode",None)=="BUSCA" and ctx["modo"] in ("BUSCA","COME"):
            ground_writer.writerow((ctx["t"],ctx["d_food"],ctx["bearing"],ctx["cb"].tasa("patas"),int(ctx["en_comida"]),int(ctx["camina"]),ctx["speed"],ctx["yaw_rate"]))
        if ground_file: step.previous_mode=ctx["modo"]
        result=distal.step(self,ctrl,ctx,env) if distal else old_step(self,ctrl)
        if contact_log and ctx.get("modo") in ("VUELA","ATERRIZA","BUSCA"):
            model=self.physics.model.ptr
            if geometry_ids is None:
                geometry_ids={i:model.geom(i).name for i in range(model.ngeom)}
                if args.experiment in (20,21,22,23,24,25,26,27):
                    import json
                    names=[i for i,name in geometry_ids.items() if name.startswith("bedroom_banana_")]
                    shape={geometry_ids[i]:dict(position_cm=model.geom_pos[i].tolist(),orientation_wxyz=model.geom_quat[i].tolist(),size=model.geom_size[i].tolist()) for i in names}
                    (out/"fruit_geometry.json").write_text(json.dumps(shape,indent=2))
            for con in self.physics.data.ptr.contact:
                g1,g2=geometry_ids[con.geom1],geometry_ids[con.geom2]
                if g2.startswith("bedroom_banana_"): g1,g2=g2,g1
                if g1.startswith("bedroom_banana_") and g2.startswith("walker/"):
                    contact_writer.writerow((ctx["t"]+.0002,g1,g2,con.dist,ctx["modo"]))
        p,_=self.pose()
        state=(ctx["j"],ctx["hambre"],ctx["d_food"],int(ctx["en_comida"]),ctx["cb"].tasa("probóscide"),ctx["comidas"],ctx["ext"]) if extra else ()
        tr.writerow((ctx["t"],*p,self.heading(),ctx["modo"],np.linalg.norm(p-target),ctx.get("yaw_cmd","") if ctx["modo"]=="VUELA" else "",*state))
        if ctx["i"]==59999 and args.experiment not in (22,23,24,25,26,27): raise Horizon()
        return result
    def render(self,camera,w,h):
        if writer is None: return np.zeros((1,1,3),dtype=np.uint8)
        frame=old_render(self,"walker/track1" if camera==1 else camera,w,h)
        writer.append_data(frame)
        return frame[:1,:1].copy()
    vida.Cerebro.paso_ms=brain
    env.Cuerpo.paso=step
    env.Cuerpo.render=render
    sys.argv=[str(SRC/"vida_de_mosca.py"),"--rapido"]
    (out/"videos/final").mkdir(parents=True,exist_ok=True)
    vida.imageio.mimsave=lambda *args,**kwargs: None
    try: vida.main()
    except Horizon: pass
    finally:
        if contact_log: contact_log.close()
        if policy_file: policy_file.close()
        if neural_record: neural_record.close()
        if distal: distal.close()
        if ground_file: ground_file.close()










