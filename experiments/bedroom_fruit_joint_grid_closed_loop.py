"""Original online controller rerun with the grid-selected post-landing joint pair.

Same upstream sensory/brain/flight/walking loop as the validated 04 closed loop.
Only the post-landing position targets of ``femur_T1_right`` and
``tibia_T1_left`` come from ``reports/bedroom-fruit-joints-05/grid_decision.json``.
No arm/robot is present, no external force is applied, and the 04 report is only
read.
"""
from __future__ import annotations

import argparse, csv, hashlib, inspect, json, math, os, random, shutil, sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
UPSTREAM = PROJECT / "reports" / "upstream-odor-navigation"
SRC = UPSTREAM / "src"
OUT_DEFAULT = PROJECT / "reports" / "bedroom-fruit-joints-05"
GRID_DECISION_DEFAULT = OUT_DEFAULT / "grid_decision.json"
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
    ap.add_argument("--grid-decision", type=Path, default=GRID_DECISION_DEFAULT)
    ap.add_argument("--femur-delta", type=float, default=None)
    ap.add_argument("--tibia-delta", type=float, default=None)
    args = ap.parse_args()
    if args.duration < 8 or args.duration > 12:
        ap.error("duration must be between 8 and 12 simulated seconds")
    decision_path = args.grid_decision.resolve()
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    best = decision["best_requested_deltas_rad"]
    FEMUR_DELTA = float(args.femur_delta if args.femur_delta is not None else best["femur_T1_right"])
    TIBIA_DELTA = float(args.tibia_delta if args.tibia_delta is not None else best["tibia_T1_left"])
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
    from dm_control import mjcf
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
    current_run = None
    exported_model = False
    def body_init(self, *a, **kw):
        nonlocal exported_model
        original_body_init(self, food_positions=())
        self.walker.set_pose(self.physics, np.asarray(START), env.quat_heading(YAW, -env.BODY_PITCH))
        self.walker.set_velocity(self.physics, np.zeros(3), np.zeros(3))
        self.physics.forward()
        model = self.physics.model
        apple_id = int(model.name2id("giant_apple", "geom"))
        mouth_tokens = ("rostrum", "haustellum", "labrum", "labellum", "proboscis", "mouth")
        mouth_inventory = []
        for gid in range(model.ngeom):
            name = str(model.id2name(gid, "geom") or f"geom_{gid}")
            if not any(token in name.lower() for token in mouth_tokens):
                continue
            body_id = int(model.geom_bodyid[gid])
            ctype, affinity = int(model.geom_contype[gid]), int(model.geom_conaffinity[gid])
            apple_ctype, apple_affinity = int(model.geom_contype[apple_id]), int(model.geom_conaffinity[apple_id])
            mouth_inventory.append({
                "geom_id": gid, "geom_name": name,
                "body_name": str(model.id2name(body_id, "body") or ""),
                "geom_type_id": int(model.geom_type[gid]),
                "geom_size_model_units": np.asarray(model.geom_size[gid], float).tolist(),
                "geom_group": int(model.geom_group[gid]),
                "contype": ctype, "conaffinity": affinity,
                "eligible_for_apple_contact_by_masks": bool((ctype & apple_affinity) or (apple_ctype & affinity)),
                "role_inferred_from_name": ("visual_mesh" if name.rsplit("/", 1)[-1] in ("rostrum", "haustellum", "labrum_left_lower", "labrum_right_lower") else "collision_or_other_named_geom"),
            })
        actuator_map = []
        for actuator_name in env.MOUTH:
            actuator_id = int(self.act_id[actuator_name])
            joint_id = int(model.actuator_trnid[actuator_id, 0])
            actuator_map.append({
                "actuator_name": actuator_name, "actuator_id": actuator_id,
                "joint_id": joint_id,
                "joint_name": str(model.id2name(joint_id, "joint") or ""),
                "qpos_address": int(model.jnt_qposadr[joint_id]),
                "control_range": np.asarray(model.actuator_ctrlrange[actuator_id], float).tolist(),
            })
        initial = {
            "condition": current_run.name if current_run else None,
            "time_s": float(self.physics.data.time),
            "qpos": np.asarray(self.physics.data.qpos, float).tolist(),
            "qvel": np.asarray(self.physics.data.qvel, float).tolist(),
            "root_xyz_cm": np.asarray(self.pose()[0], float).tolist(),
            "root_quat_wxyz": np.asarray(self.pose()[1], float).tolist(),
        }
        if current_run:
            (current_run / "initial_state.json").write_text(json.dumps(initial, indent=2), encoding="utf-8")
            (current_run / "mouth_geom_inventory.json").write_text(json.dumps({
                "fruit_geom": {"id": apple_id, "name": "giant_apple", "center_cm": FRUIT_CENTER, "radius_cm": R,
                               "contype": int(model.geom_contype[apple_id]), "conaffinity": int(model.geom_conaffinity[apple_id])},
                "mouth_geoms": mouth_inventory, "mouth_actuator_joint_map": actuator_map,
                "interpretation": "Geom-name role is an inventory hint; contype/conaffinity masks and actual contacts are authoritative.",
            }, indent=2), encoding="utf-8")
            self._fruit_mouth_geom_inventory = mouth_inventory
            self._fruit_mouth_actuator_map = actuator_map
            if not exported_model:
                model_dir = output / "baseline_live" / "model"
                model_xml = model_dir / "bedroom_giant_apple.xml"
                if not model_xml.exists():
                    mjcf.export_with_assets(self.task.root_entity.mjcf_model, str(model_dir), out_file_name="bedroom_giant_apple.xml")
                exported_model = True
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
    for cond in ("selected_closed_loop",):
        run = output / cond
        run.mkdir(parents=True, exist_ok=True)
        for name in ("brain.npz", "neurons.parquet", "neuron_neuropil_out.parquet"):
            dst=run/"data"/name; dst.parent.mkdir(parents=True,exist_ok=True)
            try: dst.hardlink_to(UPSTREAM/"data"/name)
            except OSError: shutil.copyfile(UPSTREAM/"data"/name,dst)
        random.seed(SEED); np.random.seed(SEED)
        import tensorflow as tf
        tf.random.set_seed(SEED)
        rows=[]; brain_rows=[]; event_rows=[]; latest={}; geom_first={}; run_mode=cond; external_max=[0.0]
        diagnostic_rows=[]; sparse_state_rows=[]; mouth_inventory_cache={}; posture_rows=[]; switch_checkpoint=None; posture_actuator_map=None
        current_run = run
        vida._FRUIT_SENSORY_ON = True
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
                if cond in ("baseline", "posture", "posture-bilateral", "selected_closed_loop"):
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
            nonlocal switch_checkpoint, posture_actuator_map
            loc=inspect.currentframe().f_back.f_locals
            mode_now=str(loc.get("modo","")); ext_now=float(loc.get("ext",0.0)); d0=self.physics.data; m0=self.physics.model
            support_now=bool(vida._apple_leg_contact(self))
            intervention=bool(cond in ("posture","posture-bilateral","selected_closed_loop") and mode_now=="COME" and ext_now>0.0 and support_now)
            if posture_actuator_map is None:
                # Grid-selected post-landing targets, added to the original
                # policy targets; no mouth actuator is touched.
                chosen={"femur_T1_right":("delta",FEMUR_DELTA),"tibia_T1_left":("delta",TIBIA_DELTA)}
                posture_actuator_map=[]
                for name,(strategy,amount) in chosen.items():
                    if name not in self.act_id: continue
                    aid0=int(self.act_id[name]); lo,hi=np.asarray(self.ctrlrange[aid0],float).tolist()
                    posture_actuator_map.append({"name":name,"actuator_id":aid0,"strategy":strategy,"amount":amount,
                        "interior_target":0.5*(lo+hi),"ctrlrange":[lo,hi]})
            if switch_checkpoint is None and mode_now=="COME" and ext_now>0.0 and support_now:
                switch_checkpoint={"condition":cond,"time_s":float(d0.time),"mode":mode_now,"extension":ext_now,
                    "support_contact":support_now,"qpos":np.asarray(d0.qpos,float).tolist(),"qvel":np.asarray(d0.qvel,float).tolist(),
                    "ctrl":np.asarray(d0.ctrl,float).tolist()}
                (run/"switch_checkpoint.json").write_text(json.dumps(switch_checkpoint,indent=2),encoding="utf-8")
            ctrl=np.asarray(ctrl,float).copy()
            applied=[]
            if intervention:
                for item in posture_actuator_map:
                    aid0=item["actuator_id"]; lo,hi=item["ctrlrange"]
                    before=float(np.clip(ctrl[aid0],lo,hi))
                    if item["strategy"]=="blend_midpoint":
                        desired=before+float(item["amount"])*(float(item["interior_target"])-before)
                    else:
                        desired=before+float(item["amount"])
                    ctrl[aid0]=float(np.clip(desired,lo,hi))
                    applied.append({"actuator":item["name"],"strategy":item["strategy"],"baseline_target_after_saturation":before,
                        "interior_target":float(item["interior_target"]),"posture_target":float(ctrl[aid0]),"delta":float(ctrl[aid0]-before)})
            posture_rows.append({"sim_time_s":float(d0.time),"mode":mode_now,"extension":ext_now,"apple_leg_support_contact":support_now,
                "intervention_active":intervention,"actuator_targets_json":json.dumps(applied,separators=(",",":")),"actual_applied_joint_state_json":""})
            result=original_step(self,ctrl)
            external_max[0]=max(external_max[0],float(np.abs(d0.xfrc_applied).max()),float(np.abs(d0.qfrc_applied).max()))
            post_states={}
            for item in posture_actuator_map or []:
                aid0=item["actuator_id"]; aname=item["name"]
                jname=aname if aname.startswith("walker/") else "walker/"+aname
                try:
                    jid=int(m0.name2id(jname,"joint")); qa=int(m0.jnt_qposadr[jid]); va=int(m0.jnt_dofadr[jid])
                    q=float(self.physics.data.qpos[qa]); v=float(self.physics.data.qvel[va])
                except Exception:
                    q=float("nan"); v=float("nan")
                post_states[aname]={"ctrl_actual":float(self.physics.data.ctrl[aid0]),"qpos":q,"qvel":v}
            posture_rows[-1]["actual_applied_joint_state_json"]=json.dumps(post_states,separators=(",",":"))
            latest["mode"]=mode_now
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
            # Exact full generalized state at 100 Hz (every 50 × 0.2 ms control tick).
            sample_index = len(rows) - 1
            if sample_index % 50 == 0:
                sparse_state_rows.append([t, sample_index,
                    json.dumps(np.asarray(d.qpos, float).tolist(), separators=(",", ":")),
                    json.dumps(np.asarray(d.qvel, float).tolist(), separators=(",", ":"))])
            mouth_inventory = getattr(self, "_fruit_mouth_geom_inventory", [])
            mouth_ids = [int(item["geom_id"]) for item in mouth_inventory]
            mouth_gaps = {}
            for item in mouth_inventory:
                gid=int(item["geom_id"])
                mouth_gaps[item["geom_name"]] = float(muj.mj_geomDistance(m.ptr,d.ptr,gid,aid,1e6,None))
            mouth_contacts=[]; apple_contact_detail=[]; distal_contact=False; distal_compressive=False
            distal_names=("walker/labrum_left_lower_collision","walker/labrum_right_lower_collision")
            for ci in range(d.ncon):
                c=d.contact[ci]
                other=c.geom2 if c.geom1==aid else c.geom1 if c.geom2==aid else -1
                if other in mouth_ids:
                    nm=names.get(other,str(m.id2name(other,"geom")))
                    mouth_contacts.append(("giant_apple",nm))
                    efc=int(c.efc_address); force=float(d.efc_force[efc]) if efc>=0 and efc < len(d.efc_force) else 0.0
                    is_distal=nm in distal_names
                    compressive=bool(is_distal and efc>=0 and float(c.dist)<=0.0 and force>1e-9)
                    distal_contact=distal_contact or is_distal
                    distal_compressive=distal_compressive or compressive
                    apple_contact_detail.append({"geom1":str(m.id2name(int(c.geom1),"geom") or ""),"geom2":str(m.id2name(int(c.geom2),"geom") or ""),
                        "dist_cm":float(c.dist),"efc_address":efc,"normal_solver_force":force,"contact_dim":int(c.dim),"distal_labrum":is_distal,"compressive_distal_contact":compressive})
            bits={item["geom_name"]:{"contype":item["contype"],"conaffinity":item["conaffinity"],
                 "eligible_for_apple_contact_by_masks":item["eligible_for_apple_contact_by_masks"]}
                 for item in mouth_inventory}
            named_gaps=dict(gaps)
            head_gap=min((gap for gap,name in gaps if "head" in name.lower()),default=float("inf"))
            tip_candidates=[(gap,name) for gap,name in gaps if any(k in name.lower() for k in
                            ("rostrum_collision","haustellum_collision","labrum_left_lower_collision","labrum_right_lower_collision"))]
            tip_gap,tip_name=min(tip_candidates,default=(float("inf"),""))
            thorax_pos=np.asarray(self.physics.bind(self.walker.thorax).xpos,float)
            thorax_mat=np.asarray(self.physics.bind(self.walker.thorax).xmat,float).reshape(3,3)
            radial=thorax_pos-np.asarray(FRUIT_CENTER,float); radial_len=float(np.linalg.norm(radial))
            normal=radial/radial_len if radial_len>1e-12 else np.asarray([0.,0.,1.])
            forward=thorax_mat[:,0]
            normal_part=float(np.dot(forward,normal))
            tangent_part=float(np.linalg.norm(forward-normal_part*normal))
            pitch_tangent=math.atan2(normal_part,tangent_part)
            root_gap=float(np.linalg.norm(np.asarray(p,float)-np.asarray(FRUIT_CENTER,float))-R)
            thorax_gap=radial_len-R
            tip_point=np.asarray(d.geom_xpos[int(m.name2id(tip_name,"geom"))],float) if tip_name else thorax_pos
            tip_reach=float(np.dot(thorax_pos-tip_point,normal))
            joint_states={}
            for item in getattr(self,"_fruit_mouth_actuator_map",[]):
                name=item["actuator_name"]; aid_j=int(item["actuator_id"])
                jid=int(item["joint_id"]); qa=int(item["qpos_address"]); va=int(m.jnt_dofadr[jid])
                joint_states[name]={"command":float(d.ctrl[aid_j]),"qpos":float(d.qpos[qa]),
                                    "qvel":float(d.qvel[va]),"joint_name":item["joint_name"]}
            cb_obj=loc.get("cb")
            probo_rate=float(cb_obj.tasa("probóscide")) if cb_obj is not None else float("nan")
            diagnostic_rows.append({
                "sim_time_s":t,"mode":str(loc.get("modo","")),
                "fruit_geom_id":aid,"fruit_center_cm":json.dumps(FRUIT_CENTER),"fruit_radius_cm":R,
                "root_xyz_cm":json.dumps(np.asarray(p,float).tolist()),"root_surface_gap_cm":root_gap,
                "thorax_xyz_cm":json.dumps(thorax_pos.tolist()),"thorax_surface_gap_cm":thorax_gap,
                "thorax_pitch_world_rad":math.atan2(float(-thorax_mat[2,0]), math.sqrt(float(thorax_mat[0,0]**2+thorax_mat[1,0]**2))),
                "thorax_pitch_vs_local_tangent_rad":pitch_tangent,
                "whole_body_min_surface_gap_cm":best[0],"whole_body_nearest_geom":best[1],"head_min_surface_gap_cm":head_gap,
                "nearest_proboscis_collision_geom":tip_name,"proboscis_tip_surface_gap_cm":tip_gap,
                "proboscis_tip_reach_toward_fruit_normal_cm":tip_reach,
                "mouth_geom_surface_gaps_cm_json":json.dumps(mouth_gaps,separators=(",",":")),
                "mouth_geom_contact_pairs_json":json.dumps(mouth_contacts,separators=(",",":")),
                "mouth_apple_solver_contacts_json":json.dumps(apple_contact_detail,separators=(",",":")),
                "distal_labrum_actual_contact":bool(distal_contact),"distal_labrum_compressive_contact":bool(distal_compressive),
                "feeding_proxy_contact_during_extension":bool(distal_compressive and float(loc.get("ext",0.0))>0.0),
                "mouth_geom_collision_masks_json":json.dumps(bits,separators=(",",":")),
                "all_apple_contact_geom_names_json":json.dumps(sorted(set(contacts)),separators=(",",":")),
                "proboscis_motor_rate_hz":probo_rate,"proboscis_extension_command":float(loc.get("ext",0.0)),
                "mouth_joint_command_actual_qpos_qvel_json":json.dumps(joint_states,separators=(",",":")),
            })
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
        with (run/"posture_actuator_commands.csv").open("w",newline="",encoding="utf-8") as f:
            keys=list(posture_rows[0]) if posture_rows else ["sim_time_s"]
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(posture_rows)
        with (run/"mouth_diagnostics.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(diagnostic_rows[0]) if diagnostic_rows else ["sim_time_s"])
            writer.writeheader();writer.writerows(diagnostic_rows)
        with (run/"qpos_100hz.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f);w.writerow(["sim_time_s","trajectory_sample_index","full_qpos_json","full_qvel_json"]);w.writerows(sparse_state_rows)
        log=run/"videos"/"final"/"vida_de_mosca_log.txt"
        if log.exists():
            for line in log.read_text(encoding="utf-8").splitlines():
                if "->" in line or "come" in line.lower() or "aterr" in line.lower(): event_rows.append(["", "upstream_event", line])
        with (run/"state_events.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f);w.writerow(["sim_time_s","event","detail"]);w.writerows(event_rows)
        # Force-based contact log: every recorded mouth/apple solver contact with
        # its normal force, plus per-tick distal flags.
        force_rows=[]
        for row in diagnostic_rows:
            for c in json.loads(row.get("mouth_apple_solver_contacts_json","[]")):
                force_rows.append({"sim_time_s":row["sim_time_s"],"mode":row["mode"],
                    "geom1":c["geom1"],"geom2":c["geom2"],"dist_cm":c["dist_cm"],
                    "efc_address":c["efc_address"],"normal_solver_force":c["normal_solver_force"],
                    "contact_dim":c["contact_dim"],"distal_labrum":c["distal_labrum"],
                    "compressive_distal_contact":c["compressive_distal_contact"],
                    "proboscis_extension_command":row["proboscis_extension_command"]})
        with (run/"contact_force_log.csv").open("w",newline="",encoding="utf-8") as f:
            fields=list(force_rows[0]) if force_rows else ["sim_time_s","geom1","geom2","dist_cm","efc_address","normal_solver_force","distal_labrum","compressive_distal_contact"]
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(force_rows)
        contact_ticks=[row for row in diagnostic_rows if str(row["distal_labrum_actual_contact"]).lower()=="true"]
        force_ticks=[row for row in diagnostic_rows if str(row["distal_labrum_compressive_contact"]).lower()=="true"]
        settings={"condition":cond,"seed":SEED,"duration_requested_s":args.duration,"fruit":{"name":"giant_apple","center_flybody_cm":FRUIT_CENTER,"radius_cm":R,"volume_matched_ellipsoid_axes_cm":[30,62,25],"fruit_geom_contact_active":True},"scene":{"bedroom_human_surrogate":False,"protected_zone":False,"other_competing_food":False,"fruit_bedroom_xyz_cm":[-20,85,R]},"initial":{"root_xyz_cm":START,"yaw_rad":YAW,"initial_heading_tangent":True,"initial_root_to_apple_surface_gap_cm":math.sqrt(sum((START[i]-FRUIT_CENTER[i])**2 for i in range(3)))-R,"full_qpos_qvel":"initial_state.json"},"brain":{"source":str(SRC/"vida_de_mosca.py"),"online_upstream_Cerebro":True,"original_Cuerpo_and_Janelia_policies":True,"yaw":"cb.giro_cerebral(K_GIRO_AIRE) on every VUELA update, including zero fruit odor","off":"fruit ORNs and fruit concentration c are set to zero; same ORN input keys and order"},"model":{"scene_xml":"../baseline_live/model/bedroom_giant_apple.xml","model_assets":"../baseline_live/model/","upstream_fruitfly_xml":str(PROJECT/".flybody-policy-env/Lib/site-packages/flybody/fruitfly/assets/fruitfly.xml"),"asset_export":"dm_control.mjcf.export_with_assets from compiled bedroom task root entity","mouth_inventory":"mouth_geom_inventory.json","mouth_actuator_joint_map":"mouth_geom_inventory.json"},"diagnostics":{"control_dt_s":0.0002,"mouth_diagnostics_hz":5000,"full_qpos_qvel_hz":100,"sparse_samples_every_control_ticks":50,"mouth_geoms":"all compiled geom names containing rostrum/haustellum/labrum/labellum/proboscis/mouth; distances and contacts use actual MuJoCo geom IDs","MOUTH_actuators":list(env.MOUTH),"thorax_pitch":"forward axis relative to tangent plane normal at thorax point on the apple sphere","tip_reach":"thorax-to-nearest proboscis collision geom center projected toward the sphere along local surface normal"},"video":{"path":"videos/final/vida_de_mosca.mp4","camera":"bedroom_overview","fps":25,"frame_cadence_steps":500,"frame_sample_hz":10,"control_dt_s":0.0002,"compute_device":"TensorFlow GPU list: " + str([d.name for d in tf.config.list_physical_devices("GPU")]) + "; upstream BrainSim CPU NumPy; video encoder imageio/ffmpeg default"},"contacts":{"distance":"MuJoCo mj_geomDistance exact signed distances for all named mouth geoms and whole insect geoms","contact":"actual MuJoCo ncon geom IDs, pairs, collision masks and body/geom names","physical_or_behavior_changes":True,"intervention":"selected fixed closed-loop confirmation: during COME with ext>0 and actual previous-step apple leg support only, clip original controller targets then add right T1 femur +0.215 rad and left T1 tibia +0.265 rad; no head, other leg, proboscis, sensory, navigation, or robot changes","score":"distal labrum_left/right lower collision geom, apple contact efc_address>=0, dist<=0 and efc normal solver force>1e-9; feeding proxy additionally requires ext>0","switch_checkpoint":"switch_checkpoint.json; first actual supported extension state before actuator target application"}}
        settings["grid_selection"]={"source":str(decision_path.relative_to(PROJECT)).replace("\\","/"),
            "source_sha256":hashlib.sha256(decision_path.read_bytes()).hexdigest(),
            "best_cell":decision.get("best_cell"),
            "femur_T1_right_delta_rad":FEMUR_DELTA,"tibia_T1_left_delta_rad":TIBIA_DELTA,
            "grid_mean_nearer_distal_gap_mm":decision.get("best_mean_nearer_distal_gap_mm"),
            "selection_metric":"mean over recorded extension ticks of the nearer distal labrum clearance to the apple"}
        settings["robot"]="off: no arm/robot in the scene and no arm actuator is commanded"
        settings["external_forces"]={"applied":"none","max_abs_xfrc_applied_or_qfrc_applied":external_max[0]}
        (run/"settings.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
        (run/"summary.json").write_text(json.dumps({"condition":cond,"trajectory_rows":len(rows),"posture_command_rows":len(posture_rows),"switch_checkpoint_time_s":switch_checkpoint.get("time_s") if switch_checkpoint else None,"intervention_tick_count":sum(bool(x["intervention_active"]) for x in posture_rows),"brain_input_rows":len(brain_rows),"mouth_diagnostic_rows":len(diagnostic_rows),"qpos_100hz_rows":len(sparse_state_rows),"actual_duration_s":rows[-1][0] if rows else None,"first_apple_contact_s":min((r[0] for r in rows if r[13] != "giant_apple:"),default=None),"model_xml":"../model/bedroom_giant_apple.xml","mouth_inventory":"mouth_geom_inventory.json","first_state_events":event_rows[:20],
            "grid_selection":{"source":str(decision_path.relative_to(PROJECT)).replace("\\","/"),"source_sha256":hashlib.sha256(decision_path.read_bytes()).hexdigest(),
                "femur_T1_right_delta_rad":FEMUR_DELTA,"tibia_T1_left_delta_rad":TIBIA_DELTA,
                "best_cell":decision.get("best_cell"),"grid_mean_nearer_distal_gap_mm":decision.get("best_mean_nearer_distal_gap_mm"),
                "gate":"COME && proboscis extension>0 && actual apple leg support contact"},
            "robot":"off: no arm/robot in the scene and no arm actuator is commanded",
            "external_forces":{"applied":"none","max_abs_xfrc_applied_or_qfrc_applied":external_max[0]},
            "force_based_contacts":{"mouth_apple_solver_contact_rows":len(force_rows),
                "distal_actual_contact_ticks":len(contact_ticks),
                "distal_compressive_contact_ticks":len(force_ticks),
                "contact_only_feeding_s":len(force_ticks)*0.0002,
                "log":"contact_force_log.csv"}},indent=2),encoding="utf-8")
        print(f"{cond}: wrote {len(rows)} trajectory rows and {len(brain_rows)} online brain inputs to {run}",flush=True)

if __name__ == "__main__": main()

