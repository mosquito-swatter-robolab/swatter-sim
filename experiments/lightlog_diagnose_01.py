"""Lightlog runner 01: the experiment-12 physics path (diagnose_landed_fruit_feeding_12) with the light/precise log profiles of swatter.exp_log.

Same physics, controller, seeds and CSV formats as diagnose_landed_fruit_feeding_12; that script is not changed and its
reproduction command still works. Differences: output folder is --out (default reports/lightlog-smoke-01, never the
experiment-12 folder), --duration-s shortens the run, and --log-profile {light,precise} (default light) decides what is written:
light keeps seed/settings, events, summary and run proof; precise also writes every per-tick table (same files and formats as
experiment 12; settings.json additionally carries a "seed" key). --wrench-window START,END (light only) keeps the
per-physics-tick tables inside that window. The windowed wrench snapshot of experiment 12 (0.2915-0.3015 s) is unchanged."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "reports" / "upstream-odor-navigation" / "src"
sys.path.insert(0, str(ROOT / "src"))
from swatter.exp_log import RunLog, add_log_profile_args  # noqa: E402
OUT = ROOT / "reports" / "lightlog-smoke-01"
CTRL_DT = 0.0002
PHYS_DT = 0.00005
DURATION_S = 2.2864
FRUIT_CENTER = (90.0, 85.0, (30.0 * 62.0 * 25.0) ** (1.0 / 3.0))
FRUIT_RADIUS = FRUIT_CENTER[2]
DISTAL = ("walker/labrum_left_lower_collision", "walker/labrum_right_lower_collision")
PROXIMAL = ("walker/rostrum_collision", "walker/haustellum_collision")
MOUTH = ("rostrum", "haustellum_abduct", "haustellum", "labrum_left", "labrum_right")
FIXED_LEGS = {"femur_T1_right": 0.80625, "tibia_T1_left": 1.325}


class LazyTable:
    """append()-compatible shim: field names come from the first row, rows stream through swatter.exp_log."""

    def __init__(self, log, name, windowable=True):
        self.log, self.name, self.windowable, self.table = log, name, windowable, None

    def append(self, row):
        if self.table is None:
            self.table = self.log.tick_table(self.name, list(row), self.windowable)
        self.table.write(row)


def rel(path):
    try:
        return str(Path(path).relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def patch_task(env):
    original = env.MundoAbierto.__init__

    def fruit_only_init(self, *args, **kwargs):
        original(self, food_positions=(), time_limit=100.0)
        world = self._arena.mjcf_model.worldbody
        apple = world.add("geom", name="giant_apple", type="sphere", size=(FRUIT_RADIUS,),
                          pos=FRUIT_CENTER, rgba=(0.78, 0.12, 0.16, 1.0),
                          friction=(0.8, 0.005, 0.0001), contype=1, conaffinity=1)
        # Keep all upstream fly geoms (their names are unprefixed). Remove only
        # the arena floor and predator proxy; the empty mocap body remains so the
        # integration-state layout stays compatible with the saved checkpoint.
        for geom in list(world.find_all("geom")):
            name = geom.name or ""
            if name in {"groundplane", "predator_geom"}:
                geom.remove()

    env.MundoAbierto.__init__ = fruit_only_init


def model_names(model):
    geoms = {i: (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom_{i}")
             for i in range(model.ngeom)}
    return geoms


def fly_geom_ids(model, body):
    root = int(body.physics.bind(body.walker.root_body).element_id)
    parents = np.asarray(model.body_parentid, dtype=int)
    bodies = {root}
    for _ in range(model.nbody):
        bodies.update(i for i, parent in enumerate(parents) if int(parent) in bodies)
    return {i for i, bid in enumerate(model.geom_bodyid) if int(bid) in bodies}

def leg_group(name):
    for leg in ("T1_left","T1_right","T2_left","T2_right","T3_left","T3_right"):
        if f"_{leg}_" in name:
            return leg
    return ""

def contact_class(name):
    n=name.lower()
    if any(x in n for x in ("tarsus","claw")): return "tarsus_claw"
    if any(x in n for x in ("coxa","femur","tibia")): return "remaining_leg_segment"
    if any(x in n for x in ("labrum","labellum","haustellum","rostrum","proboscis","mouth")): return "mouth"
    return "other"


def apple_contacts(model, data, apple_id, fly_ids, names):
    apple_any = False
    leg_support = False
    mouth_contacts = []
    apple_names = []
    for ci in range(data.ncon):
        c = data.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        if apple_id not in (g1, g2):
            continue
        other = g2 if g1 == apple_id else g1
        if other not in fly_ids:
            continue
        name = names[other]
        apple_any = True
        apple_names.append(name)
        lower = name.lower()
        if any(token in lower for token in ("tarsus", "claw", "tibia", "femur", "coxa")):
            leg_support = True
        if name in (*DISTAL, *PROXIMAL):
            force = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(model, data, ci, force)
            efc = int(c.efc_address)
            mouth_contacts.append({
                "geom1": names[g1], "geom2": names[g2], "other_geom": name,
                "dist_cm": float(c.dist), "efc_address": efc, "contact_dim": int(c.dim),
                "normal_solver_force": float(force[0]), "tangential_force_1": float(force[1]),
                "tangential_force_2": float(force[2]),
                "distal_labrum": name in DISTAL,
                "compressive": bool(efc >= 0 and float(c.dist) <= 0.0 and float(force[0]) > 1e-9),
            })
    return apple_any, leg_support, mouth_contacts, sorted(set(apple_names))


def main():
    global OUT, DURATION_S
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", required=True)
    parser.add_argument("--source", choices=("pose07", "pose08"), required=True)
    parser.add_argument("--source-seed", type=int, choices=(101, 102, 103), default=None)
    parser.add_argument("--brain-seed", type=int, choices=(0, 101, 102, 103), required=True)
    parser.add_argument("--environment-seed", type=int, choices=(0, 101, 102, 103), required=True)
    parser.add_argument("--physics-log-mode", choices=("full", "query_free"), default="full")
    parser.add_argument("--out", type=Path, default=OUT, help="output folder (never use the experiment-12 folder)")
    parser.add_argument("--duration-s", type=float, default=DURATION_S, help="simulated seconds (experiment 12 uses 2.2864)")
    add_log_profile_args(parser)
    args = parser.parse_args()
    if args.out.resolve() == (ROOT / "reports" / "landed-fruit-feeding-12").resolve():
        raise SystemExit("refusing to write into the experiment-12 reports folder")
    OUT, DURATION_S = args.out.resolve(), args.duration_s
    if args.source == "pose07":
        if args.source_seed is not None:
            raise ValueError("pose07 uses source seed 0; omit --source-seed")
        state_npz = ROOT / "reports" / "bedroom-fruit-joints-04" / "baseline_live" / "switch_state.npz"
        state_json = ROOT / "reports" / "bedroom-fruit-joints-04" / "baseline_live" / "switch_state.json"
        state_key = "mj_state_integration"
    else:
        if args.source_seed not in (101, 102, 103):
            raise ValueError("pose08 requires --source-seed 101, 102, or 103")
        state_npz = ROOT / "reports" / "landed-fruit-feeding-08" / f"seed{args.source_seed}" / "settled_state.npz"
        state_json = ROOT / "reports" / "landed-fruit-feeding-08" / f"seed{args.source_seed}" / "settled_state.json"
        state_key = "mj_state_integration"
    sys.path.insert(0, str(SRC))
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow.python.framework.type_spec as legacy_type_spec
    sys.modules.setdefault("tensorflow.python.framework.type_spec_registry", legacy_type_spec)
    import mundo_abierto_env as env
    import vida_de_mosca as vida
    from janelia_policy import load_policy
    from dm_control import mjcf

    patch_task(env)
    body = env.Cuerpo(food_positions=())
    model = body.physics.model.ptr
    data = body.physics.data.ptr
    apple_id = int(body.physics.model.name2id("giant_apple", "geom"))
    mouth_geom_ids = {name: int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))
                      for name in (*DISTAL, *PROXIMAL)}
    thorax_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "walker/thorax"))
    names = model_names(model)
    fly_ids = fly_geom_ids(model, body)
    root_body_id = int(body.physics.bind(body.walker.root_body).element_id)
    fly_mass = float(model.body_subtreemass[root_body_id])
    source_meta = json.loads(state_json.read_text(encoding="utf-8"))
    state = np.asarray(np.load(state_npz)[state_key], dtype=float)
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state_size = int(mujoco.mj_stateSize(model, state_spec))
    if state_size != len(state):
        raise RuntimeError(f"isolated model state size {state_size} != source integration state {len(state)}")
    if model.nq != len(source_meta["qpos"]) or model.nv != len(source_meta["qvel"]):
        raise RuntimeError("isolated model qpos/qvel layout differs from the captured checkpoint")
    mujoco.mj_setState(model, data, state, state_spec)
    body.physics.forward()
    np.testing.assert_array_equal(np.asarray(body.physics.data.qpos), np.asarray(source_meta["qpos"]))
    np.testing.assert_array_equal(np.asarray(body.physics.data.qvel), np.asarray(source_meta["qvel"]))
    np.testing.assert_array_equal(np.asarray(body.physics.data.ctrl), np.asarray(source_meta["ctrl"]))
    initial_contact = apple_contacts(model, data, apple_id, fly_ids, names)
    if not initial_contact[1]:
        raise RuntimeError("exact restored state has no physical apple leg support")
    if initial_contact[2]:
        raise RuntimeError(f"initial source pose already has mouth solver contact: {initial_contact[2]}")
    forbidden = [name for name in names.values()
                 if any(token in name.lower() for token in
                        ("bedroom", "human", "protected", "robot", "banana", "food_", "floor"))]
    if forbidden:
        raise RuntimeError(f"non-apple world geom remains: {forbidden}")
    robot_actuators = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                       for i in range(model.nu)
                       if "robot" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "").lower()]
    if robot_actuators:
        raise RuntimeError(f"robot actuators present: {robot_actuators}")

    OUT.mkdir(parents=True, exist_ok=True)
    model_dir = OUT / "model" if args.log_profile == "precise" else Path(tempfile.mkdtemp(prefix="lightlog_model_"))
    model_dir.mkdir(parents=True, exist_ok=True)
    model_mjb = model_dir / "landed_fly_apple.mjb"
    model_xml = model_dir / "landed_fly_apple.xml"
    mujoco.mj_saveModel(model, str(model_mjb))
    if args.log_profile == "precise":
        mjcf.export_with_assets(body.task.root_entity.mjcf_model, str(model_dir),
                                out_file_name=model_xml.name)
    integrator = {"model_sha256": sha256(model_mjb),
                  "model_timestep_s": float(model.opt.timestep),
                  "mujoco_integrator_enum": int(model.opt.integrator),
                  "mujoco_solver_enum": int(model.opt.solver),
                  "control_dt_s": CTRL_DT, "physics_substeps_per_control": int(round(CTRL_DT / PHYS_DT)),
                  "physics_step_api": "dm_control Physics.step via upstream Cuerpo.paso"}
    integrator_hash = hashlib.sha256(json.dumps(integrator, sort_keys=True).encode()).hexdigest()
    write_json(OUT / "integrator_manifest.json", {**integrator, "integrator_hash": integrator_hash})
    mouths = []
    for gid, name in names.items():
        if any(token in name.lower() for token in ("rostrum", "haustellum", "labrum", "labellum", "proboscis", "mouth")):
            mouths.append({"geom_id": gid, "name": name,
                           "contype": int(model.geom_contype[gid]),
                           "conaffinity": int(model.geom_conaffinity[gid])})
    write_json(OUT / "model_inventory.json", {
        "model_mjb": rel(model_mjb),
        "model_xml": rel(model_xml) if args.log_profile == "precise" else None,
        "model_sha256": sha256(model_mjb),
        "fruit": {"geom_id": apple_id, "geom": "giant_apple",
                  "center_cm": np.asarray(model.geom_pos[apple_id], float).tolist(),
                  "radius_cm": float(model.geom_size[apple_id, 0]),
                  "friction": np.asarray(model.geom_friction[apple_id], float).tolist(),
                  "contype": int(model.geom_contype[apple_id]),
                  "conaffinity": int(model.geom_conaffinity[apple_id])},
        "distal_geoms": [{"geom_id": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name),
                          "name": name} for name in DISTAL],
        "mouth_geoms": mouths,
        "dimensions": {"nq": int(model.nq), "nv": int(model.nv), "nu": int(model.nu),
                       "ngeom": int(model.ngeom), "nbody": int(model.nbody),
                       "nmocap": int(model.nmocap), "restored_ncon": int(body.physics.data.ncon)},
        "scene_audit": {"human_geoms": 0, "robot_actuators": 0, "bedroom_geoms": 0,
                        "floor_geoms": 0, "empty_inert_mocap_body_retained_for_state_layout": True},
    })
    write_json(OUT / f"{args.condition}_source_state.json", {
        "source_state": rel(state_npz),
        "source_state_sha256": sha256(state_npz),
        "integrator_hash": integrator_hash,
        "source_kind": args.source, "source_seed": args.source_seed,
        "source_time_s": source_meta["time_s"], "mode": source_meta.get("mode", "COME"),
        "integration_state_size": state_size,
        "qpos_qvel_ctrl_restored_exactly": True,
        "apple_leg_support_contact": True,
        "initial_distal_contact": False,
        "initial_mouth_solver_contact_count": 0,
        "apple_contact_geoms": initial_contact[3],
    })

    # The baseline smoke is implemented first; screen arms are added only after
    # this same live controller path has proved state restoration and support.
    condition = args.condition
    trial = OUT / condition
    trial.mkdir(parents=True, exist_ok=True)
    log = RunLog(trial, args.log_profile, args.wrench_window)
    for filename in ("brain.npz", "neurons.parquet", "neuron_neuropil_out.parquet"):
        source = ROOT / "reports" / "upstream-odor-navigation" / "data" / filename
        dest = trial / "data" / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            try:
                dest.hardlink_to(source)
            except OSError:
                shutil.copyfile(source, dest)

    policy = load_policy("walking")
    tf = __import__("tensorflow")
    # Reproduce the inherited non-neural RNG order while separating the BrainSim RNG.
    # Policy loads before seeding, as in 07/08; then environment RNGs are seeded,
    # checkpoint is restored, WPG reset is called, and Cerebro is constructed.
    tf.random.set_seed(args.environment_seed)
    random.seed(args.environment_seed)
    np.random.seed(args.environment_seed)
    mujoco.mj_setState(model, data, state, state_spec)
    body.physics.forward()
    body.sens_hist.clear()
    body.wpg.reset()
    start_time = float(body.physics.data.time)
    start_pos, _ = body.pose()
    ghost = env.Fantasma(start_pos[:2], body.heading(), float(start_pos[2]))
    old_cwd = Path.cwd()
    os.chdir(trial)
    try:
        cb = vida.Cerebro()
        cb.sim.rng = np.random.default_rng(args.brain_seed)
    finally:
        os.chdir(old_cwd)

    mouth_act_ids = {name: int(body.act_id[name]) for name in MOUTH}
    joint_act_ids = {"head_pitch": int(body.act_id["head"]), **mouth_act_ids,
                     **{name: int(body.act_id[name]) for name in FIXED_LEGS}}
    joint_map = {}
    for label, aid in joint_act_ids.items():
        aname = "head" if label == "head_pitch" else label
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "walker/" + aname)
        joint_map[label] = {"actuator_id": aid, "joint_id": jid,
                            "qpos_address": int(model.jnt_qposadr[jid]),
                            "dof_address": int(model.jnt_dofadr[jid]),
                            "ctrlrange": np.asarray(model.actuator_ctrlrange[aid], float).tolist()}
    steps = round(DURATION_S / CTRL_DT)
    hunger = 1.0
    brain_acc = 0.0
    walk_act = np.zeros(59, dtype=float)
    rows, mouth_rows, joint_rows, brain_rows, contact_rows, event_rows, qpos_rows = [], [], [], [], [], [], []
    physics_tick_rows = LazyTable(log, "physics_tick_log.csv")
    event_qpos_rows = LazyTable(log, "qpos_50us_event.csv")
    wrench_contact_rows, wrench_tick_rows = (LazyTable(log, "contact_wrench_per_contact.csv"),
                                             LazyTable(log, "contact_wrench_by_tick.csv"))
    foot_group_geoms = {}
    for segment in ("T1", "T2", "T3"):
        for side in ("left", "right"):
            key = f"{segment}_{side}"
            foot_group_geoms[key] = [name for name in names.values()
                                     if f"_{segment}_{side}" in name and
                                     ("tarsus" in name.lower() or "claw" in name.lower())]
    brain_update_count = 0
    last_brain_update_time = start_time
    event_rows.append({"sim_time_s": start_time, "elapsed_s": 0.0,
                       "event": "branch_start", "detail": f"exact {args.source} source pose; environment seed {args.environment_seed}; fresh brain seed {args.brain_seed}"})
    # qpos row zero is the exact state; later rows are every 50 control ticks.
    qpos_rows.append({"sim_time_s": start_time, "elapsed_s": 0.0, "trajectory_row_index": 0,
                      "full_qpos_json": json.dumps(np.asarray(body.physics.data.qpos, float).tolist()),
                      "full_qvel_json": json.dumps(np.asarray(body.physics.data.qvel, float).tolist())})
    external_max = 0.0
    ext_ticks = taste_brain_ticks = body_contact_ticks = leg_support_ticks = 0
    distal_contact_ticks = {"left": 0, "right": 0}
    distal_force_ticks = {"left": 0, "right": 0}
    distal_force_ext_ticks = {"left": 0, "right": 0}
    state_now = "COME"

    for step_idx in range(1, steps + 1):
        apple_any, apple_leg, _, _ = apple_contacts(model, data, apple_id, fly_ids, names)
        inputs = {"gusto": 120.0} if apple_any and state_now == "COME" and hunger > 0.2 else {}
        tactile = body.touch() if state_now == "COME" else None
        brain_acc += CTRL_DT * 1000.0
        brain_updates_this_control = 0
        while brain_acc >= 1.0 - 1e-10:
            cb.paso_ms(inputs, tacto=tactile)
            brain_acc -= 1.0
            brain_updates_this_control += 1
            brain_update_count += 1
            last_brain_update_time = float(data.time)
            brain_rows.append({"sim_time_s": float(body.physics.data.time),
                               "elapsed_s": float(body.physics.data.time) - start_time,
                               "mode": state_now, "gusto_hz": float(inputs.get("gusto", 0.0)),
                               "tactile_values_json": "" if tactile is None else json.dumps(np.asarray(tactile, float).tolist()),
                               "proboscis_motor_rate_hz": cb.tasa("probóscide"),
                               "extension_command": float(np.clip(cb.tasa("probóscide") / (3 * vida.UMBRAL_PROBO), 0, 1)),
                               "hunger": hunger, "ordered_input_keys_json": json.dumps(list(inputs))})
            taste_brain_ticks += int("gusto" in inputs)

        ext = float(np.clip(cb.tasa("probóscide") / (3 * vida.UMBRAL_PROBO), 0, 1))
        ctrl = body.ctrl_base()
        if step_idx % env.WALK_EVERY == 1:
            walk_act = policy(body.obs_caminar(ghost.futuro(65, env.WALK_EVERY * CTRL_DT, 0.0, 0.0)))
        body.poner_caminata(ctrl, walk_act)
        body.alas_plegadas(ctrl)
        body.probóscide(ctrl, ext)
        fixed_log = {}
        if state_now == "COME" and ext > 0.0 and apple_leg:
            for name, delta in FIXED_LEGS.items():
                aid = joint_act_ids[name]
                lo, hi = model.actuator_ctrlrange[aid]
                base_target = float(np.clip(ctrl[aid], lo, hi))
                ctrl[aid] = float(np.clip(base_target + delta, lo, hi))
                fixed_log[name] = {"base_target": base_target, "requested_delta_rad": delta,
                                   "command": float(ctrl[aid]), "applied_delta_rad": float(ctrl[aid] - base_target),
                                   "ctrlrange": [float(lo), float(hi)]}
        interventions = []
        if ext > 0.0:
            label, requested_delta = "labrum_right", 0.15
            aid = joint_act_ids[label]
            lo, hi = model.actuator_ctrlrange[aid]
            before = float(np.clip(ctrl[aid], lo, hi))
            ctrl[aid] = float(np.clip(before + requested_delta, lo, hi))
            interventions.append({"joint": label, "requested_delta_rad": requested_delta,
                                  "base_target_rad": before, "command_rad": float(ctrl[aid]),
                                  "applied_delta_rad": float(ctrl[aid] - before),
                                  "ctrlrange_rad": [float(lo), float(hi)]})
        applied_commands = {}
        for label, meta in joint_map.items():
            aid = meta["actuator_id"]
            applied_commands[label] = {
                "command": float(np.clip(ctrl[aid], *meta["ctrlrange"])),
                "qpos_before_step_rad": float(body.physics.data.qpos[meta["qpos_address"]]),
                "qvel_before_step_rad_s": float(body.physics.data.qvel[meta["dof_address"]]),
                "ctrlrange_rad": meta["ctrlrange"],
                "requested_delta_rad": float(FIXED_LEGS.get(label, 0.15 if label == "labrum_right" else 0.0)),
            }
        # Mirror upstream Cuerpo.paso exactly: clipped control, set_control,
        # four dm_control Physics.step substeps, then one sensory-history update.
        ctrl = np.clip(ctrl, body.ctrlrange[:, 0], body.ctrlrange[:, 1])
        body.physics.set_control(ctrl)
        for substep_index in range(1, int(round(CTRL_DT / PHYS_DT)) + 1):
            if not body.physics.legacy_step or int(model.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_RK4):
                raise RuntimeError("12 requires the verified legacy Euler step sequence")
            force_time = float(data.time)
            force_elapsed = force_time - start_time
            mujoco.mj_subtreeVel(model, data)
            pre_com = np.asarray(data.subtree_com[root_body_id], float).copy()
            pre_linvel = np.asarray(data.subtree_linvel[root_body_id], float).copy()
            pre_angmom = np.asarray(data.subtree_angmom[root_body_id], float).copy()
            pre_qpos = np.asarray(data.qpos, float).copy()
            pre_qvel = np.asarray(data.qvel, float).copy()
            pre_ctrl = np.asarray(data.ctrl, float).copy()
            pre_apple_center = np.asarray(data.geom_xpos[apple_id], float).copy()
            wrench_snapshot = None
            mujoco.mj_step2(model, data)
            if 0.2915 <= force_elapsed <= 0.3015:
                contacts=[]
                qfrc_contact_plus=np.zeros(model.nv); qfrc_contact_minus=np.zeros(model.nv)
                for ci in range(data.ncon):
                    con=data.contact[ci]; g1,g2=int(con.geom1),int(con.geom2)
                    if apple_id not in (g1,g2): continue
                    other=g2 if g1==apple_id else g1
                    if other not in fly_ids: continue
                    local=np.zeros(6,dtype=np.float64)
                    if int(con.efc_address)>=0: mujoco.mj_contactForce(model,data,ci,local)
                    frame=np.asarray(con.frame,float).reshape(3,3).copy()
                    point=np.asarray(con.pos,float).copy()
                    fly_body=int(model.geom_bodyid[other])
                    fgeom2=frame.T@local[:3]; tgeom2=frame.T@local[3:]
                    mujoco.mj_applyFT(model,data,fgeom2,tgeom2,point,fly_body,qfrc_contact_plus)
                    mujoco.mj_applyFT(model,data,-fgeom2,-tgeom2,point,fly_body,qfrc_contact_minus)
                    contacts.append({"geom1_id":g1,"geom2_id":g2,"other_id":other,
                      "dist":float(con.dist),"efc_address":int(con.efc_address),"dim":int(con.dim),
                      "frame":frame,"pos":point,
                      "local_force":local.copy()})
                wrench_snapshot={"time":force_time,"elapsed":force_elapsed,"com":pre_com,"linvel_pre":pre_linvel,
                  "angmom_pre":pre_angmom,"qpos_pre":pre_qpos,"qvel_pre":pre_qvel,"ctrl":pre_ctrl,
                  "apple_center":pre_apple_center,"contacts":contacts,
                  "qfrc_constraint":np.asarray(data.qfrc_constraint,float).copy(),
                  "qfrc_contact_plus":qfrc_contact_plus,"qfrc_contact_minus":qfrc_contact_minus,
                  "qacc":np.asarray(data.qacc,float).copy(),
                  "qfrc_smooth":np.asarray(data.qfrc_smooth,float).copy(),
                  "qfrc_actuator":np.asarray(data.qfrc_actuator,float).copy(),
                  "qfrc_passive":np.asarray(data.qfrc_passive,float).copy(),
                  "qfrc_bias":np.asarray(data.qfrc_bias,float).copy(),
                  "qfrc_applied":np.asarray(data.qfrc_applied,float).copy(),
                  "qfrc_gravcomp":np.asarray(data.qfrc_gravcomp,float).copy(),
                  "act":np.asarray(data.act,float).copy(),
                  "actuator_force":np.asarray(data.actuator_force,float).copy(),
                  "actuator_moment":np.asarray(data.actuator_moment,float).copy(),
                  "moment_rowadr":np.asarray(data.moment_rowadr,int).copy(),
                  "moment_rownnz":np.asarray(data.moment_rownnz,int).copy(),
                  "moment_colind":np.asarray(data.moment_colind,int).copy(),
                  "actuator_names":[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_ACTUATOR,i) or f"actuator_{i}" for i in range(model.nu)],
                  "mass_matrix":None}
                mass_sparse=np.asarray(data.qM,float).copy()
                mass_full=np.zeros((model.nv,model.nv),dtype=np.float64)
                mujoco.mj_fullM(model,mass_full,mass_sparse)
                wrench_snapshot["mass_matrix"]=mass_full
            mujoco.mj_step1(model, data)
            mujoco.mj_subtreeVel(model, data)
            if wrench_snapshot is not None:
                wrench_snapshot["linvel_post"]=np.asarray(data.subtree_linvel[root_body_id],float).copy()
                wrench_snapshot["angmom_post"]=np.asarray(data.subtree_angmom[root_body_id],float).copy()
                wrench_snapshot["post_time"]=float(data.time)
            tick_time = float(data.time)
            tick_elapsed = tick_time - start_time
            if args.physics_log_mode == "query_free":
                physics_tick_rows.append({
                    "physics_tick_index": (step_idx - 1) * int(round(CTRL_DT / PHYS_DT)) + substep_index,
                    "sim_time_s": tick_time, "elapsed_s": tick_elapsed,
                    "controller_step_index": step_idx, "substep_index": substep_index,
                    "mode": state_now, "brain_update_count": brain_update_count,
                    "brain_updates_this_control_step": brain_updates_this_control,
                    "brain_refreshed_this_substep": bool(brain_updates_this_control and substep_index == 1),
                    "last_brain_update_time_s": last_brain_update_time,
                    "brain_input_keys_json": json.dumps(list(inputs)),
                    "gusto_hz": float(inputs.get("gusto", 0.0)),
                    "proboscis_motor_rate_hz": float(cb.tasa("probóscide")),
                    "extension_command": ext, "live_ncon_observed_read_only": int(data.ncon),
                })
                continue
            tick_apple_any, tick_leg_support, tick_mouth, tick_apple_names = apple_contacts(
                model, data, apple_id, fly_ids, names)
            left_gid = mouth_geom_ids[DISTAL[0]]
            right_gid = mouth_geom_ids[DISTAL[1]]
            left_gap = float(mujoco.mj_geomDistance(model, data, left_gid, apple_id, 1e6, None))
            right_gap = float(mujoco.mj_geomDistance(model, data, right_gid, apple_id, 1e6, None))
            left_actual = any(c["other_geom"] == DISTAL[0] for c in tick_mouth)
            right_actual = any(c["other_geom"] == DISTAL[1] for c in tick_mouth)
            left_compressive = any(c["other_geom"] == DISTAL[0] and c["compressive"] for c in tick_mouth)
            right_compressive = any(c["other_geom"] == DISTAL[1] and c["compressive"] for c in tick_mouth)
            left_force = max((c["normal_solver_force"] for c in tick_mouth if c["other_geom"] == DISTAL[0]), default=0.0)
            right_force = max((c["normal_solver_force"] for c in tick_mouth if c["other_geom"] == DISTAL[1]), default=0.0)
            if wrench_snapshot is not None:
                com = wrench_snapshot["com"]
                apple_center = wrench_snapshot["apple_center"]
                apple_radius = float(model.geom_size[apple_id,0])
                groups = ["net_apple_fly","mouth","other_apple_fly"]
                for leg in ("T1_left","T1_right","T2_left","T2_right","T3_left","T3_right"):
                    groups += [f"{leg}_all_leg",f"{leg}_tarsus_claw",f"{leg}_remaining_segments"]
                sums = {key: {"fx":0.0,"fy":0.0,"fz":0.0,"tx":0.0,"ty":0.0,"tz":0.0,
                              "normal_signed":0.0,"normal_compressive":0.0,"normal_tension_signed":0.0,
                              "compressive_contact_count":0,"tensile_contact_count":0,"contact_count":0} for key in groups}
                def add_wrench(key, fw, tw, outward_force):
                    sums[key]["fx"] += fw[0]; sums[key]["fy"] += fw[1]; sums[key]["fz"] += fw[2]
                    sums[key]["tx"] += tw[0]; sums[key]["ty"] += tw[1]; sums[key]["tz"] += tw[2]
                    sums[key]["normal_signed"] += outward_force
                    sums[key]["normal_compressive"] += max(0.0,outward_force)
                    sums[key]["normal_tension_signed"] += min(0.0,outward_force)
                    sums[key]["compressive_contact_count"] += int(outward_force>1e-9)
                    sums[key]["tensile_contact_count"] += int(outward_force<-1e-9)
                    sums[key]["contact_count"] += 1
                tick_id = (step_idx - 1) * int(round(CTRL_DT / PHYS_DT)) + substep_index
                for conrow in wrench_snapshot["contacts"]:
                    g1,g2=conrow["geom1_id"],conrow["geom2_id"]
                    other=conrow["other_id"]
                    fly_is_geom2=(g2==other)
                    sign=1.0 if fly_is_geom2 else -1.0
                    lname=names[other]; leg=leg_group(lname); cls=contact_class(lname)
                    local=conrow["local_force"]
                    frame=conrow["frame"]
                    force_world=sign*(frame.T@local[:3])
                    couple_world=sign*(frame.T@local[3:])
                    point=conrow["pos"]
                    moment=np.cross(point-com,force_world)+couple_world
                    radial=point-apple_center
                    radial_norm=np.linalg.norm(radial)
                    outward=radial/radial_norm if radial_norm else np.zeros(3)
                    arm=np.asarray(point-com,float)
                    row={"physics_tick_index":tick_id,"sim_time_s":wrench_snapshot["time"],"elapsed_s":wrench_snapshot["elapsed"],
                      "geom1":names[g1],"geom2":names[g2],"other_geom":lname,"other_leg_group":leg,
                      "contact_class":cls,"apple_is_geom1":bool(g1==apple_id),"fly_is_geom2":fly_is_geom2,
                      "active_solver_contact":bool(conrow["efc_address"]>=0),"efc_address":conrow["efc_address"],
                      "contact_dim":conrow["dim"],"signed_contact_dist_cm":conrow["dist"],
                      "contact_pos_world_cm_json":json.dumps(point.tolist()),"contact_frame_rows_world_json":json.dumps(frame.tolist()),
                      "contact_force_local_6_json":json.dumps(local.tolist()),"force_on_fly_world_native_json":json.dumps(force_world.tolist()),
                      "contact_couple_on_fly_world_native_json":json.dumps(couple_world.tolist()),
                      "fly_com_world_cm_json":json.dumps(com.tolist()),"fly_subtree_mass_native":fly_mass,
                      "moment_arm_cm_json":json.dumps(arm.tolist()),"moment_about_fly_com_native_json":json.dumps(moment.tolist()),
                      "apple_radial_outward_unit_json":json.dumps(outward.tolist()),
                      "normal_alignment_outward":float(np.dot(frame[0],outward)),
                      "force_projection_apple_outward_native":float(np.dot(force_world,outward)),
                      "normal_force_on_fly_native":float(np.dot(force_world,outward)),
                      "force_on_apple_world_native_json":json.dumps((-force_world).tolist()),
                      "compressive_normal_on_fly_native":max(0.0,float(np.dot(force_world,outward))),
                      "tensile_normal_on_fly_signed_native":min(0.0,float(np.dot(force_world,outward))),
                      "extension_command":ext,"force_state_sim_time_s":wrench_snapshot["time"],
                      "force_state_elapsed_s":wrench_snapshot["elapsed"],"post_step_sim_time_s":wrench_snapshot["post_time"],
                      "force_state_qpos_json":json.dumps(wrench_snapshot["qpos_pre"].tolist(),separators=(",",":")),
                      "force_state_qvel_json":json.dumps(wrench_snapshot["qvel_pre"].tolist(),separators=(",",":")),
                      "force_state_ctrl_json":json.dumps(wrench_snapshot["ctrl"].tolist(),separators=(",",":"))}
                    wrench_contact_rows.append(row)
                    outforce=float(np.dot(force_world,outward))
                    add_wrench("net_apple_fly",force_world,moment,outforce)
                    if leg:
                        add_wrench(f"{leg}_all_leg",force_world,moment,outforce)
                        add_wrench(f"{leg}_{'tarsus_claw' if cls=='tarsus_claw' else 'remaining_segments'}",force_world,moment,outforce)
                    elif cls=="mouth": add_wrench("mouth",force_world,moment,outforce)
                    else: add_wrench("other_apple_fly",force_world,moment,outforce)
                momentum_dt=float(wrench_snapshot["post_time"]-wrench_snapshot["time"])
                dpdt=fly_mass*(wrench_snapshot["linvel_post"]-wrench_snapshot["linvel_pre"])/momentum_dt
                dhdt=(wrench_snapshot["angmom_post"]-wrench_snapshot["angmom_pre"])/momentum_dt
                adhesion_ctrl={mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_ACTUATOR,i):float(wrench_snapshot["ctrl"][i])
                    for i in range(model.nu) if "adhere_" in (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_ACTUATOR,i) or "")}
                for group,vals in sums.items():
                    wrench_tick_rows.append({"physics_tick_index":tick_id,"sim_time_s":wrench_snapshot["time"],"elapsed_s":wrench_snapshot["elapsed"],
                      "post_step_sim_time_s":wrench_snapshot["post_time"],"momentum_dt_s":momentum_dt,
                      "group":group,"contact_count":vals["contact_count"],"fly_mass_native":fly_mass,
                      "fly_com_world_cm_json":json.dumps(com.tolist()),"fx_world_native":vals["fx"],"fy_world_native":vals["fy"],"fz_world_native":vals["fz"],
                      "tx_about_com_native":vals["tx"],"ty_about_com_native":vals["ty"],"tz_about_com_native":vals["tz"],
                      "normal_force_on_fly_outward_signed_native":vals["normal_signed"],
                      "normal_force_on_fly_compressive_native":vals["normal_compressive"],
                      "normal_force_on_fly_tensile_signed_native":vals["normal_tension_signed"],
                      "compressive_contact_count":vals["compressive_contact_count"],"tensile_contact_count":vals["tensile_contact_count"],
                      "apple_center_world_cm_json":json.dumps(apple_center.tolist()),"apple_radius_cm":apple_radius,
                      "whole_fly_dp_dt_world_native_json":json.dumps(dpdt.tolist()),"whole_fly_dH_dt_world_native_json":json.dumps(dhdt.tolist()),
                      "whole_fly_vcom_pre_json":json.dumps(wrench_snapshot["linvel_pre"].tolist()),
                      "whole_fly_vcom_post_json":json.dumps(wrench_snapshot["linvel_post"].tolist()),
                      "whole_fly_H_pre_json":json.dumps(wrench_snapshot["angmom_pre"].tolist()),
                      "whole_fly_H_post_json":json.dumps(wrench_snapshot["angmom_post"].tolist()),
                      "adhesion_actuator_ctrls_json":json.dumps(adhesion_ctrl,sort_keys=True),
                      "qfrc_constraint_json":json.dumps(wrench_snapshot["qfrc_constraint"].tolist(),separators=(",",":")),
                      "qfrc_contact_assume_apple_to_fly_json":json.dumps(wrench_snapshot["qfrc_contact_plus"].tolist(),separators=(",",":")),
                      "qfrc_contact_opposite_sign_json":json.dumps(wrench_snapshot["qfrc_contact_minus"].tolist(),separators=(",",":")),
                      "qacc_pre_step2_json":json.dumps(wrench_snapshot["qacc"].tolist(),separators=(",",":")),
                      "qfrc_smooth_json":json.dumps(wrench_snapshot["qfrc_smooth"].tolist(),separators=(",",":")),
                      "qfrc_actuator_json":json.dumps(wrench_snapshot["qfrc_actuator"].tolist(),separators=(",",":")),
                      "qfrc_passive_json":json.dumps(wrench_snapshot["qfrc_passive"].tolist(),separators=(",",":")),
                      "qfrc_bias_json":json.dumps(wrench_snapshot["qfrc_bias"].tolist(),separators=(",",":")),
                      "qfrc_applied_json":json.dumps(wrench_snapshot["qfrc_applied"].tolist(),separators=(",",":")),
                      "qfrc_gravcomp_json":json.dumps(wrench_snapshot["qfrc_gravcomp"].tolist(),separators=(",",":")),
                      "act_json":json.dumps(wrench_snapshot["act"].tolist(),separators=(",",":")),
                      "actuator_force_json":json.dumps(wrench_snapshot["actuator_force"].tolist(),separators=(",",":")),
                      "actuator_moment_json":json.dumps(wrench_snapshot["actuator_moment"].tolist(),separators=(",",":")),
                      "moment_rowadr_json":json.dumps(wrench_snapshot["moment_rowadr"].tolist(),separators=(",",":")),
                      "moment_rownnz_json":json.dumps(wrench_snapshot["moment_rownnz"].tolist(),separators=(",",":")),
                      "moment_colind_json":json.dumps(wrench_snapshot["moment_colind"].tolist(),separators=(",",":")),
                      "actuator_names_json":json.dumps(wrench_snapshot["actuator_names"],separators=(",",":")),
                      "mass_matrix_json":json.dumps(wrench_snapshot["mass_matrix"].tolist(),separators=(",",":"))})
                event_qpos_rows.append({
                    "physics_tick_index": (step_idx - 1) * int(round(CTRL_DT / PHYS_DT)) + substep_index,
                    "sim_time_s": tick_time, "elapsed_s": tick_elapsed,
                    "controller_step_index": step_idx, "substep_index": substep_index,
                    "extension_command": ext,
                    "left_distal_gap_cm": left_gap, "right_distal_gap_cm": right_gap,
                    "left_distal_actual_contact": left_actual, "right_distal_actual_contact": right_actual,
                    "left_distal_compressive_contact": left_compressive,
                    "right_distal_compressive_contact": right_compressive,
                    "left_distal_normal_solver_force": left_force,
                    "mouth_solver_pairs_json": json.dumps(tick_mouth, separators=(",", ":")),
                    "any_foot_apple_support": any("tarsus" in n.lower() or "claw" in n.lower() for n in tick_apple_names),
                    "full_qpos_json": json.dumps(np.asarray(data.qpos, float).tolist(), separators=(",", ":")),
                    "full_qvel_json": json.dumps(np.asarray(data.qvel, float).tolist(), separators=(",", ":")),
                    "ctrl_json": json.dumps(np.asarray(data.ctrl, float).tolist(), separators=(",", ":")),
                })
            foot_hits = {key: [name for name in geoms if name in tick_apple_names]
                         for key, geoms in foot_group_geoms.items()}
            foot_bits = {key: bool(value) for key, value in foot_hits.items()}
            nonfoot_leg_names = [n for n in tick_apple_names
                                 if any(token in n.lower() for token in ("coxa", "femur", "tibia"))]
            mouth_contacts_json = json.dumps(tick_mouth, separators=(",", ":"))
            physics_tick_rows.append({
                "physics_tick_index": (step_idx - 1) * int(round(CTRL_DT / PHYS_DT)) + substep_index,
                "sim_time_s": tick_time, "elapsed_s": tick_elapsed,
                "controller_step_index": step_idx, "substep_index": substep_index,
                "mode": state_now, "brain_update_count": brain_update_count,
                "brain_updates_this_control_step": brain_updates_this_control,
                "brain_refreshed_this_substep": bool(brain_updates_this_control and substep_index == 1),
                "last_brain_update_time_s": last_brain_update_time,
                "brain_input_keys_json": json.dumps(list(inputs)),
                "gusto_hz": float(inputs.get("gusto", 0.0)),
                "proboscis_motor_rate_hz": float(cb.tasa("probóscide")),
                "extension_command": ext,
                "left_distal_gap_cm": left_gap, "right_distal_gap_cm": right_gap,
                "left_distal_actual_contact": left_actual, "right_distal_actual_contact": right_actual,
                "left_distal_compressive_contact": left_compressive,
                "right_distal_compressive_contact": right_compressive,
                "left_distal_normal_solver_force": left_force,
                "right_distal_normal_solver_force": right_force,
                "distal_union_compressive_during_extension": bool((left_compressive or right_compressive) and ext > 0),
                "mouth_solver_pairs_json": mouth_contacts_json,
                "any_apple_body_contact": tick_apple_any,
                "any_leg_apple_support": tick_leg_support,
                "any_foot_apple_support": any(foot_bits.values()),
                **{f"foot_contact_{key}": value for key, value in foot_bits.items()},
                "foot_contact_geom_names_json": json.dumps([n for vals in foot_hits.values() for n in vals]),
                "other_leg_support_geom_names_json": json.dumps(nonfoot_leg_names),
                "apple_contact_geoms_json": json.dumps(tick_apple_names),
                "root_x_cm": float(data.qpos[0]), "root_y_cm": float(data.qpos[1]),
                "root_z_cm": float(data.qpos[2]),
            })
        body.sens_hist.append(body.physics.data.sensordata.copy())
        if len(body.sens_hist) > env.WALK_EVERY:
            body.sens_hist.pop(0)
        sim_time = float(body.physics.data.time)
        elapsed = sim_time - start_time
        if state_now == "COME":
            hunger -= 0.35 * CTRL_DT * ext
            if hunger <= 0.2:
                hunger = 0.0
                state_now = "DESCANSA"
                event_rows.append({"sim_time_s": sim_time, "elapsed_s": elapsed,
                                   "event": "hunger_threshold", "detail": "upstream COME hunger threshold reached"})
        ext_ticks += int(ext > 0)
        external = max(float(np.abs(body.physics.data.xfrc_applied).max()),
                       float(np.abs(body.physics.data.qfrc_applied).max()))
        external_max = max(external_max, external)
        apple_any, apple_leg, mouth_contacts, apple_contact_names = apple_contacts(
            model, data, apple_id, fly_ids, names)
        body_contact_ticks += int(apple_any)
        leg_support_ticks += int(apple_leg)
        distances = {}
        for name, gid in mouth_geom_ids.items():
            distances[name] = float(mujoco.mj_geomDistance(model, data, gid, apple_id, 1e6, None))
        left = any(c["other_geom"] == DISTAL[0] for c in mouth_contacts)
        right = any(c["other_geom"] == DISTAL[1] for c in mouth_contacts)
        left_force = any(c["other_geom"] == DISTAL[0] and c["compressive"] for c in mouth_contacts)
        right_force = any(c["other_geom"] == DISTAL[1] and c["compressive"] for c in mouth_contacts)
        distal_contact_ticks["left"] += int(left)
        distal_contact_ticks["right"] += int(right)
        distal_force_ticks["left"] += int(left_force)
        distal_force_ticks["right"] += int(right_force)
        distal_force_ext_ticks["left"] += int(left_force and ext > 0)
        distal_force_ext_ticks["right"] += int(right_force and ext > 0)
        for contact in mouth_contacts:
            contact_rows.append({
                "sim_time_s": sim_time, "elapsed_s": elapsed, **contact,
                "extension_command": ext,
                "compressive_during_extension": bool(contact["compressive"] and ext > 0),
            })
        pos, quat = body.pose()
        thorax = np.asarray(data.xpos[thorax_id], float)
        center = np.asarray(data.geom_xpos[apple_id], float)
        radial = thorax - center
        radial_len = float(np.linalg.norm(radial))
        normal = radial / radial_len
        rot = np.asarray(data.xmat[thorax_id], float).reshape(3, 3)
        forward = rot[:, 0]
        pitch_tangent = float(np.arctan2(np.dot(forward, normal),
                                         np.linalg.norm(forward - np.dot(forward, normal) * normal)))
        row_index = len(rows)
        rows.append({
            "sim_time_s": sim_time, "elapsed_s": elapsed, "step_index": step_idx, "mode": state_now,
            "hunger": hunger, "apple_body_contact": apple_any, "apple_leg_support_contact": apple_leg,
            "taste_active": bool(apple_any and state_now == "COME"), "extension_command": ext,
            "proboscis_motor_rate_hz": cb.tasa("probóscide"),
            "root_x_cm": float(pos[0]), "root_y_cm": float(pos[1]), "root_z_cm": float(pos[2]),
            "root_quat_wxyz_json": json.dumps(np.asarray(quat, float).tolist()),
            "yaw_rad": float(body.heading()), "thorax_x_cm": float(thorax[0]),
            "thorax_y_cm": float(thorax[1]), "thorax_z_cm": float(thorax[2]),
            "thorax_surface_gap_cm": radial_len - FRUIT_RADIUS,
            "thorax_pitch_vs_local_tangent_rad": pitch_tangent,
            "all_apple_contact_geoms_json": json.dumps(apple_contact_names),
            "distal_left_contact": left, "distal_right_contact": right,
            "distal_left_compressive": left_force, "distal_right_compressive": right_force,
            "distal_union_compressive_during_extension": bool((left_force or right_force) and ext > 0),
            "max_abs_external_force": external,
        })
        mouth_rows.append({
            "sim_time_s": sim_time, "elapsed_s": elapsed, "mode": state_now,
            "extension_command": ext, "fruit_geom_id": apple_id,
            "fruit_center_cm_json": json.dumps(center.tolist()), "fruit_radius_cm": FRUIT_RADIUS,
            "left_distal_geom": DISTAL[0], "left_distal_gap_cm": distances[DISTAL[0]],
            "right_distal_geom": DISTAL[1], "right_distal_gap_cm": distances[DISTAL[1]],
            "rostrum_collision_gap_cm": distances[PROXIMAL[0]],
            "haustellum_collision_gap_cm": distances[PROXIMAL[1]],
            "distal_left_actual_contact": left, "distal_right_actual_contact": right,
            "distal_left_compressive_contact": left_force, "distal_right_compressive_contact": right_force,
            "distal_union_compressive_during_extension": bool((left_force or right_force) and ext > 0),
            "mouth_solver_contacts_json": json.dumps(mouth_contacts, separators=(",", ":")),
            "all_apple_contact_geoms_json": json.dumps(apple_contact_names),
        })
        actual = {}
        for label, meta in joint_map.items():
            aid = meta["actuator_id"]
            actual[label] = {
                "command": float(data.ctrl[aid]),
                "qpos_rad": float(data.qpos[meta["qpos_address"]]),
                "qvel_rad_s": float(data.qvel[meta["dof_address"]]),
                "ctrlrange_rad": meta["ctrlrange"],
                "fixed_leg_target": fixed_log.get(label),
            }
        joint_rows.append({
            "sim_time_s": sim_time, "elapsed_s": elapsed, "step_index": step_idx,
            "mode": state_now, "apple_leg_support_contact": apple_leg,
            "actuator_commands_json": json.dumps(applied_commands, separators=(",", ":")),
            "actual_joint_state_json": json.dumps(actual, separators=(",", ":")),
            "fixed_leg_targets_json": json.dumps(fixed_log, separators=(",", ":")),
            "intervention_json": json.dumps(interventions, separators=(",", ":")),
        })
        if step_idx % 50 == 0:
            qpos_rows.append({"sim_time_s": sim_time, "elapsed_s": elapsed,
                              "trajectory_row_index": row_index + 1,
                              "full_qpos_json": json.dumps(np.asarray(data.qpos, float).tolist()),
                              "full_qvel_json": json.dumps(np.asarray(data.qvel, float).tolist())})

    fields = {
        "trajectory.csv": list(rows[0]),
        "mouth_diagnostics.csv": list(mouth_rows[0]),
        "joint_commands.csv": list(joint_rows[0]),
        "brain_input.csv": list(brain_rows[0]) if brain_rows else [
            "sim_time_s", "elapsed_s", "mode", "gusto_hz", "tactile_values_json",
            "proboscis_motor_rate_hz", "extension_command", "hunger", "ordered_input_keys_json"],
        "qpos_100hz.csv": list(qpos_rows[0]),
        "contact_force_log.csv": ["sim_time_s", "elapsed_s", "geom1", "geom2", "other_geom",
                                  "dist_cm", "efc_address", "contact_dim", "normal_solver_force",
                                  "tangential_force_1", "tangential_force_2", "distal_labrum",
                                  "compressive", "extension_command", "compressive_during_extension"],
        "events.csv": ["sim_time_s", "elapsed_s", "event", "detail"],
    }
    for name, table_rows in (("trajectory.csv", rows), ("mouth_diagnostics.csv", mouth_rows),
                             ("joint_commands.csv", joint_rows), ("brain_input.csv", brain_rows),
                             ("qpos_100hz.csv", qpos_rows), ("contact_force_log.csv", contact_rows)):
        if table_rows:
            table = log.tick_table(name, fields[name], windowable=False)
            for row in table_rows:
                table.write(row)
    for row in event_rows:
        log.event(row["sim_time_s"], row["elapsed_s"], row["event"], row["detail"])
    extension_rows = [r for r in mouth_rows if float(r["extension_command"]) > 0]
    nearer = [min(float(r["left_distal_gap_cm"]), float(r["right_distal_gap_cm"])) * 10.0
              for r in extension_rows]
    def longest_run(values):
        best = current = 0
        for value in values:
            current = current + 1 if value else 0
            best = max(best, current)
        return best * CTRL_DT
    distal_actual_union = [bool(r["distal_left_actual_contact"] or r["distal_right_actual_contact"])
                           for r in mouth_rows]
    distal_compressive_union = [bool(r["distal_left_compressive_contact"] or r["distal_right_compressive_contact"])
                                for r in mouth_rows]
    distal_compressive_ext = [bool(r["distal_union_compressive_during_extension"])
                              for r in mouth_rows]
    summary = {
        "condition": condition, "duration_requested_s": DURATION_S,
        "duration_simulated_s": float(data.time) - start_time, "seed": args.brain_seed,
        "source_pose": args.source, "source_pose_seed": args.source_seed,
        "brain_seed": args.brain_seed, "environment_rng_seed": args.environment_seed,
        "source_state_sha256": sha256(state_npz),
        "integrator_hash": integrator_hash,
        "mode_start": "COME", "brain_init": f"fresh seed-{args.brain_seed} BrainSim with zero neural state at exact source checkpoint",
        "state_checkpoint_time_s": start_time, "state_vector_size": state_size,
        "qpos_qvel_ctrl_restored_exactly": True,
        "fixed_leg_corrections_rad": FIXED_LEGS,
        "intervention": {"joint": "labrum_right", "requested_delta_rad": 0.15},
        "nonzero_extension_ticks": ext_ticks, "gustatory_brain_ticks": taste_brain_ticks,
        "actual_apple_contact_ticks": body_contact_ticks, "apple_leg_support_ticks": leg_support_ticks,
        "apple_leg_support_fraction": leg_support_ticks / steps,
        "distal_actual_contact_ticks": distal_contact_ticks,
        "distal_compressive_contact_ticks": distal_force_ticks,
        "distal_compressive_during_extension_ticks": distal_force_ext_ticks,
        "distal_compressive_contact_union_s": sum(int(r["distal_union_compressive_during_extension"]) for r in rows) * CTRL_DT,
        "distal_actual_contact_union_s": sum(distal_actual_union) * CTRL_DT,
        "distal_compressive_contact_union_s_any_extension": sum(distal_compressive_union) * CTRL_DT,
        "longest_contiguous_distal_actual_contact_s": longest_run(distal_actual_union),
        "longest_contiguous_distal_compressive_contact_s": longest_run(distal_compressive_union),
        "longest_contiguous_distal_compressive_during_extension_s": longest_run(distal_compressive_ext),
        "max_abs_external_force": external_max,
        "mean_nearer_distal_gap_extension_mm": float(np.mean(nearer)) if nearer else None,
        "min_nearer_distal_gap_extension_mm": float(np.min(nearer)) if nearer else None,
        "trajectory_rows": len(rows), "qpos_100hz_rows": len(qpos_rows),
        "robot": False, "odor_navigation": False, "human_surrogate": False,
    }
    log.metrics(summary)
    log.settings({
        "seed": args.brain_seed, "condition": condition, "source_pose": args.source, "source_pose_seed": args.source_seed,
        "brain_seed": args.brain_seed, "environment_rng_seed": args.environment_seed,
        "mode_start": "COME", "state_checkpoint": rel(state_npz),
        "source_state_sha256": sha256(state_npz),
        "integrator_hash": integrator_hash,
        "duration_s": DURATION_S, "control_dt_s": CTRL_DT, "physics_dt_s": PHYS_DT,
        "fruit": {"geom": "giant_apple", "center_cm": FRUIT_CENTER, "radius_cm": FRUIT_RADIUS,
                  "friction": [0.8, 0.005, 0.0001], "contype": 1, "conaffinity": 1},
        "brain": {"source": str(SRC / "vida_de_mosca.py"), "Cerebro": "original upstream class",
                  "fresh_seed": args.brain_seed, "separate_from_environment_seed": True,
                  "environment_seed": args.environment_seed,
                  "gusto_hz": 120, "taste_gate": "actual apple/body geom contact only",
                  "odor_inputs": "none", "navigation": "none",
                  "proboscis_ext": "clip(Cerebro.tasa('probóscide')/(3*UMBRAL_PROBO),0,1)"},
        "walking_policy": "original Janelia walking policy; COME stationary local reference, speed=0 and yaw_rate=0",
        "fixed_leg_deltas_rad": FIXED_LEGS,
        "intervention": {"joint": "labrum_right", "requested_delta_rad": 0.15},
        "intervention_application": "after original controllers and fixed leg correction; only when extension_command>0",
        "qpos": "initial state row at elapsed 0; then 100 Hz every 50 control steps",
        "contacts": "actual MuJoCo apple geom ID pairs; positive solver force requires efc_address>=0, contact distance<=0 and normal force>1e-9",
        "external_forces": "none",
    })
    write_json(trial / "run_proof.json", {
        "status": "complete", "condition": condition, "source_pose": args.source,
        "source_pose_seed": args.source_seed, "brain_seed": args.brain_seed,
        "environment_rng_seed": args.environment_seed,
        "source_state_sha256": sha256(state_npz), "integrator_hash": integrator_hash,
        "state_vector_size": state_size, "exact_restore": True,
        "restored_leg_support": True, "initial_distal_contact": False,
        "nonzero_extension_ticks": ext_ticks, "taste_brain_ticks": taste_brain_ticks,
        "trial_folder": condition,
    })
    manifest = log.finish()
    if args.log_profile != "precise":
        shutil.rmtree(model_dir, ignore_errors=True)
    print(json.dumps({"log_profile": manifest["log_profile"], "tick_tables": manifest["tick_tables"]}), flush=True)
    print(json.dumps({"status": "trial_complete", "condition": condition, "state_vector_size": state_size,
                      "nq": int(model.nq), "nv": int(model.nv), "nu": int(model.nu),
                      "ngeom": int(model.ngeom), "apple_geom_id": apple_id,
                      "support_contacts": initial_contact[3],
                      "duration_s": summary["duration_simulated_s"],
                      "extension_ticks": ext_ticks, "taste_brain_ticks": taste_brain_ticks,
                      "mean_gap_mm": summary["mean_nearer_distal_gap_extension_mm"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()


