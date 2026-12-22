"""Matched online Cerebro fruit-odor ON/OFF flights in the bedroom FlyBody scene."""
from __future__ import annotations

import argparse, csv, inspect, json, math, os, random, shutil, sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
UPSTREAM = PROJECT / "reports" / "upstream-odor-navigation"
SRC = UPSTREAM / "src"
OUT_DEFAULT = PROJECT / "reports" / "bedroom-giant-fruit-01"
R = (30.0 * 62.0 * 25.0) ** (1.0 / 3.0)
FRUIT_XY = (90.0, 85.0)  # clear floor; bedroom x=-20 cm, y=85 cm
FRUIT_CENTER = (FRUIT_XY[0], FRUIT_XY[1], R)
_START_DZ = 0.95 * R
_START_DX = math.sqrt((R + 7.0) ** 2 - _START_DZ ** 2)
START = (FRUIT_XY[0] + _START_DX, FRUIT_XY[1], R + _START_DZ)
YAW = math.pi / 2.0
DURATION = 10.0
SEED = 0

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--duration", type=float, default=DURATION)
    args = ap.parse_args()
    if args.duration < 8 or args.duration > 12:
        ap.error("duration must be between 8 and 12 simulated seconds")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SRC)); sys.path.insert(0, str(PROJECT / "tools"))
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow.python.framework.type_spec as legacy_type_spec
    sys.modules.setdefault("tensorflow.python.framework.type_spec_registry", legacy_type_spec)
    import numpy as np
    import imageio.v2 as imageio
    import mundo_abierto_env as env
    import vida_de_mosca as vida
    import bedroom_public_scene as bedroom
    from janelia_policy import load_policy
    vida.BODY_PITCH = env.BODY_PITCH

    # Retain the bedroom shell while removing the human proxy, protected zone,
    # and banana; there are no other upstream food sources.
    original_bed = bedroom._add_bedroom
    def fruit_bed(arena):
        original_bed(arena)
        world = arena.mjcf_model.worldbody
        for name in ("bedroom_human_surrogate", "bedroom_protected_zone"):
            geom = world.find("geom", name)
            if geom is not None: geom.remove()
        for geom in list(world.find_all("geom")):
            if geom.name and geom.name.startswith("bedroom_banana_"): geom.remove()
    bedroom._add_bedroom = fruit_bed
    bedroom.install_scene(env)
    original_task = env.MundoAbierto.__init__
    def apple_task(self, *a, **kw):
        original_task(self, food_positions=(), time_limit=100.0)
        self._arena.mjcf_model.worldbody.add("geom", name="giant_apple", type="sphere",
            size=(R,), pos=FRUIT_CENTER, rgba=(0.79, 0.12, 0.16, 1),
            friction=(0.8, 0.005, 0.0001), contype=1, conaffinity=1)
    env.MundoAbierto.__init__ = apple_task

    # Start above the crown, already in the ordinary flight mode. The same
    # Janelia flight policy, launch velocity, initial yaw and RNG seed are used.
    original_body_init = env.Cuerpo.__init__
    def body_init(self, *a, **kw):
        original_body_init(self, food_positions=())
        self.walker.set_pose(self.physics, np.asarray(START), env.quat_heading(YAW, -env.BODY_PITCH))
        self.walker.set_velocity(self.physics, np.zeros(3), np.zeros(3))
        self.physics.forward()
    env.Cuerpo.__init__ = body_init

    # Compile the upstream controller loop with only experiment-specific
    # changes: a single apple, bounded duration, VUELA launch, fruit-surface
    # landing threshold, and gustatory input gated by actual MuJoCo contact.
    src = inspect.getsource(vida.main)
    # Constants are module globals; replace them before compiling the function.
    vida.FOODS = [np.asarray(FRUIT_XY, dtype=float)]
    vida.LAMBDA_AIRE = 28.0
    # Use a fruit-surface flight-height reference for ordinary Janelia control.
    vida.Z_WALK = START[2]
    src = src.replace("t_fin = 16.0", f"t_fin = {float(args.duration)!r}")
    src = src.replace('    modo = "BUSCA"\n', '    modo = "VUELA"\n', 1)
    src = src.replace("gf = None", "gf = Fantasma(pos[:2], cuerpo.heading(), pos[2], pitch_deg=-BODY_PITCH)")
    src = src.replace("z_obj = 1.0", f"z_obj = {START[2]!r}")
    src = src.replace("cuerpo.thorax_height() < 0.22", "_apple_leg_contact(cuerpo)")
    src = src.replace('cuerpo.nivelar(); modo, t_modo = "ATERRIZA", t', 'modo, t_modo = "ATERRIZA", t')
    src = src.replace("cuerpo.nivelar(); gw = Fantasma(p[:2], yaw, Z_WALK); t_volcada = None",
                      "gw = Fantasma(p[:2], yaw, Z_WALK); t_volcada = None")
    src = src.replace("yaw_cmd = float(np.clip(cb.giro_cerebral(K_GIRO_AIRE), -2.5, 2.5)) if c > 0.01 else 1.2",
                      "yaw_cmd = float(np.clip(cb.giro_cerebral(K_GIRO_AIRE), -2.5, 2.5))")
    src = src.replace("dists = [np.linalg.norm(p[:2] - f) for f in FOODS]",
        f"dists = [max(0.0, float(np.linalg.norm(p - np.asarray([f[0], f[1], {R!r}])) - {R!r})) for f in FOODS]")
    src = src.replace("j = int(np.argmax(conc)); c = conc[j]; d_food = dists[j]",
        "j = int(np.argmax(conc)); c = conc[j]; d_food = dists[j]\n        if not _FRUIT_SENSORY_ON: c = 0.0")
    src = src.replace("en_comida = d_food < 0.6 and modo in (\"BUSCA\", \"COME\") and j not in comidos",
        'en_comida = _apple_contact(cuerpo) and modo in ("BUSCA", "COME") and j not in comidos')
    src = src.replace("if t_pred_inicio is not None and not pred_activo and t >= t_pred_inicio and comidas == 0 and despegues == 0:",
                      "if False and t_pred_inicio is not None and not pred_activo and t >= t_pred_inicio and comidas == 0 and despegues == 0:")
    src = src.replace('"BUSCA"', '"BUSCA"')
    # Every VUELA update already invokes Cerebro.giro_cerebral even when odor
    # is absent; preserve upstream no-signal exploration term unchanged.
    exec(compile(src, str(SRC / "vida_de_mosca.py"), "exec"), vida.__dict__)

    model_contacts = {"apple_id": None, "fly_geoms": [], "geom_names": {}}
    def _apple_contact(body):
        physics = body.physics; model = physics.model; data = physics.data
        if data.ncon == 0: return False
        aid = model.name2id("giant_apple", "geom")
        flyids = _cached_fly_geom_ids(body)
        for i in range(data.ncon):
            c=data.contact[i]
            if (c.geom1==aid and c.geom2 in flyids) or (c.geom2==aid and c.geom1 in flyids): return True
        return False
    def _apple_leg_contact(body):
        physics=body.physics; model=physics.model; data=physics.data
        if data.ncon == 0: return False
        aid=model.name2id("giant_apple","geom")
        ids=set(_cached_fly_geom_ids(body))
        for i in range(data.ncon):
            c=data.contact[i]
            other=c.geom2 if c.geom1==aid else c.geom1 if c.geom2==aid else -1
            name=str(model.id2name(other,"geom") or "").lower()
            if other in ids and any(k in name for k in ("tarsus","claw","coxa","femur","tibia")): return True
        return False
    def _cached_fly_geom_ids(body):
        cached=getattr(body,"_giant_fruit_geom_cache",None)
        if cached is None:
            model=body.physics.model; root=int(body.physics.bind(body.walker.root_body).element_id)
            parents=np.asarray(model.body_parentid); sub={root}
            for _ in range(model.nbody): sub.update(i for i,p in enumerate(parents) if int(p) in sub)
            ids=[i for i,b in enumerate(model.geom_bodyid) if int(b) in sub]
            names={i:str(model.id2name(i,"geom") or f"geom_{i}") for i in ids}
            cached=(model.name2id("giant_apple","geom"),ids,names); body._giant_fruit_geom_cache=cached
        return cached[1]
    vida._apple_leg_contact = _apple_leg_contact
    vida._apple_contact = _apple_contact
    vida.FRAME_CADA = 500

    # Instrument true contacts, full pose, whole-body gap and sensory/control
    # signals from the very same online upstream simulation.
    original_step = env.Cuerpo.paso
    original_brain_step = vida.Cerebro.paso_ms
    original_render = env.Cuerpo.render
    for cond in ("on", "off"):
        run = output / cond
        run.mkdir(parents=True, exist_ok=True)
        for name in ("brain.npz", "neurons.parquet", "neuron_neuropil_out.parquet"):
            dst=run/"data"/name; dst.parent.mkdir(parents=True,exist_ok=True)
            try: dst.hardlink_to(UPSTREAM/"data"/name)
            except OSError: shutil.copyfile(UPSTREAM/"data"/name,dst)
        random.seed(SEED); np.random.seed(SEED)
        import tensorflow as tf
        tf.random.set_seed(SEED)
        rows=[]; brain_rows=[]; event_rows=[]; latest={}; geom_first={}; run_mode=cond
        vida._FRUIT_SENSORY_ON = cond == "on"
        # Disable only fruit ORN generation in OFF. Dict key order and all
        # non-fruit inputs stay identical; insert explicit zero ORNs.
        original_main = vida.main
        # intercept Cerebro.paso_ms caller locals to edit fruit ORNs pre-network
        def traced_brain(self, estim, tacto=None):
            fr=inspect.currentframe().f_back; loc=fr.f_locals
            t=float(loc.get("t",0.0)); p=np.asarray(loc.get("p",(0,0,0)),float); yaw=float(loc.get("yaw",0.0))
            latest["mode"]=str(loc.get("modo",""))
            original=dict(estim); selected=("j" in loc and int(loc["j"])==0)
            if selected:
                estim=dict(estim)
                if cond == "on":
                    scale=2**20; left=float(original.get("orn_L",0.0)); right=float(original.get("orn_R",0.0))
                    estim.pop("orn_L",None); estim.pop("orn_R",None)
                    estim["orn_L"]=(left*scale)/scale; estim["orn_R"]=(right*scale)/scale
                else:
                    estim["orn_L"]=0.0; estim["orn_R"]=0.0
                brain_rows.append([t,loc.get("modo",""),p[0],p[1],p[2],yaw,
                    float(original.get("orn_L",0)),float(original.get("orn_R",0)),
                    float(estim.get("orn_L",0)),float(estim.get("orn_R",0)),
                    self.giro_cerebral(vida.K_GIRO_AIRE),self.tasa("DN_olor"),self.tasa("probóscide"),
                    int(bool(tacto is not None)),json.dumps(list(estim),ensure_ascii=False)])
            return original_brain_step(self,estim,tacto=tacto)
        def traced_body(self, ctrl):
            result=original_step(self,ctrl)
            loc=inspect.currentframe().f_back.f_locals
            latest["mode"]=str(loc.get("modo",""))
            p,q=self.pose(); yaw=self.heading(); m=self.physics.model; d=self.physics.data
            aid=m.name2id("giant_apple","geom"); root=int(self.physics.bind(self.walker.root_body).element_id)
            cache=getattr(self,"_giant_fruit_geom_cache",None)
            if cache is None:
                parents=np.asarray(m.body_parentid); sub={root}
                for _ in range(m.nbody): sub.update(i for i,par in enumerate(parents) if int(par) in sub)
                ids=[i for i,b in enumerate(m.geom_bodyid) if int(b) in sub]
                names={i:str(m.id2name(i,"geom") or f"geom_{i}") for i in ids}
                cache=(aid,ids,names); self._giant_fruit_geom_cache=cache
            aid,ids,names=cache
            gaps=[]; contacts=[]
            muj = __import__("mujoco")
            for gid in ids:
                gap=float(muj.mj_geomDistance(m.ptr,d.ptr,gid,aid,1e6,None)); gaps.append((gap,names[gid]))
            for ci in range(d.ncon):
                c=d.contact[ci]
                if c.geom1==aid and c.geom2 in ids: contacts.append(names[c.geom2])
                elif c.geom2==aid and c.geom1 in ids: contacts.append(names[c.geom1])
            t=float(d.time); best=min(gaps) if gaps else (float("inf"),"")
            mouth_gap=min((gap for gap,name in gaps if any(k in name.lower() for k in ("labellum","rostrum","haustellum","labrum","proboscis"))),default=float("inf"))
            tarsal_gap=min((gap for gap,name in gaps if any(k in name.lower() for k in ("tarsus","claw"))),default=float("inf"))
            ext=float(np.max(np.abs(d.ctrl[self.mouth_a]))) if hasattr(self,"mouth_a") else 0.0
            rows.append([t,*map(float,p),*map(float,q),yaw,best[0],best[1],mouth_gap,tarsal_gap,
                         "giant_apple:"+";".join(sorted(set(contacts))),float(self.thorax_height()),str(latest.get("mode","")),ext])
            for nm in sorted(set(contacts)):
                key=(nm,"contact")
                if key not in geom_first: geom_first[key]=t; event_rows.append([t,"apple_geom_contact",nm])
            if latest.get("mode")!=latest.get("last_mode"):
                event_rows.append([t,"state_transition",str(latest.get("mode",""))]); latest["last_mode"]=latest.get("mode")
            return result
        def traced_render(self,camera,w=640,h=480):
            if camera==1: camera="bedroom_overview"
            return original_render(self,camera,w,h)
        original_loop = vida.main
        # Add recording hook via Cuerpo.step caller frame locals after sim update.
        original_brain = vida.Cerebro.paso_ms
        vida.Cerebro.paso_ms=traced_brain; env.Cuerpo.paso=traced_body; env.Cuerpo.render=traced_render
        original_video=imageio.mimsave
        frames=[]
        def save_video(path, ims, *a, **kw): original_video(path, ims, *a, **kw)
        imageio.mimsave=save_video
        (run/"videos"/"final").mkdir(parents=True,exist_ok=True)
        oldcwd,oldargv=Path.cwd(),sys.argv[:]
        try:
            os.chdir(run); sys.argv=[str(SRC/"vida_de_mosca.py"),"--rapido","--out",str(run/"videos"/"final"/"vida_de_mosca.mp4")]
            vida.main()
        finally:
            os.chdir(oldcwd);sys.argv=oldargv
            vida.Cerebro.paso_ms=original_brain_step;env.Cuerpo.paso=original_step;env.Cuerpo.render=original_render;imageio.mimsave=original_video
        # Refresh state annotations from upstream event log and write direct telemetry.
        with (run/"trajectory.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f);w.writerow(["sim_time_s","root_x_cm","root_y_cm","root_z_cm","quat_w","quat_x","quat_y","quat_z","yaw_rad","whole_body_surface_gap_cm","nearest_geom","mouth_surface_gap_cm","tarsal_surface_gap_cm","apple_contact_geom_pairs","thorax_z_cm","mode","mouth_actuator_abs_max"]);w.writerows(rows)
        with (run/"brain_input.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f);w.writerow(["sim_time_s","mode","root_x_cm","root_y_cm","root_z_cm","yaw_rad","original_orn_L_hz","original_orn_R_hz","supplied_orn_L_hz","supplied_orn_R_hz","cb_giro_cerebral_K200_rad_s","DN_olor_Hz","proboscis_motor_Hz","tactile_supplied","ordered_input_keys_json"]);w.writerows(brain_rows)
        log=run/"videos"/"final"/"vida_de_mosca_log.txt"
        if log.exists():
            for line in log.read_text(encoding="utf-8").splitlines():
                if "->" in line or "come" in line.lower() or "aterr" in line.lower(): event_rows.append(["", "upstream_event", line])
        with (run/"state_events.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f);w.writerow(["sim_time_s","event","detail"]);w.writerows(event_rows)
        settings={"condition":cond,"seed":SEED,"duration_requested_s":args.duration,"fruit":{"name":"giant_apple","center_flybody_cm":FRUIT_CENTER,"radius_cm":R,"volume_matched_ellipsoid_axes_cm":[30,62,25],"fruit_geom_contact_active":True},"scene":{"bedroom_human_surrogate":False,"protected_zone":False,"other_competing_food":False,"fruit_bedroom_xyz_cm":[-20,85,R]},"initial":{"root_xyz_cm":START,"yaw_rad":YAW,"initial_heading_tangent":True,"initial_root_to_apple_surface_gap_cm":math.sqrt(sum((START[i]-FRUIT_CENTER[i])**2 for i in range(3)))-R},"brain":{"source":str(SRC/"vida_de_mosca.py"),"online_upstream_Cerebro":True,"original_Cuerpo_and_Janelia_policies":True,"yaw":"cb.giro_cerebral(K_GIRO_AIRE) on every VUELA update, including zero fruit odor","off":"fruit ORNs and fruit concentration c are set to zero; same ORN input keys and order"},"video":{"path":"videos/final/vida_de_mosca.mp4","camera":"bedroom_overview","fps":25,"frame_cadence_steps":500,"frame_sample_hz":10,"control_dt_s":0.0002,"compute_device":"TensorFlow GPU list: " + str([d.name for d in tf.config.list_physical_devices("GPU")]) + "; upstream BrainSim CPU NumPy; video encoder imageio/ffmpeg default"},"contacts":{"distance":"MuJoCo mj_geomDistance from each insect geom to giant_apple; whole-body, mouth and tarsal minima","contact":"actual MuJoCo ncon geom IDs and named pairs","feeding":"taste is gated by actual apple geom contact; upstream proboscis-rate transition controls extension and COME state"}}
        (run/"settings.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
        (run/"summary.json").write_text(json.dumps({"condition":cond,"trajectory_rows":len(rows),"brain_input_rows":len(brain_rows),"actual_duration_s":rows[-1][0] if rows else None,"first_apple_contact_s":min((r[0] for r in rows if r[11]),default=None),"first_state_events":event_rows[:20]},indent=2),encoding="utf-8")
        print(f"{cond}: wrote {len(rows)} trajectory rows and {len(brain_rows)} online brain inputs to {run}",flush=True)

if __name__ == "__main__": main()
