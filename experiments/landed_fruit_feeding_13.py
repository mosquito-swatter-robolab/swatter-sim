"""Experiment 13: held-out landed pose 104 and neural seed 104, correction off/on.

Both arms restore the same settled integration state and use the same BrainSim
RNG seed and environment RNG seed. The only difference is the existing right
labrum +0.15 rad request, applied only while the proboscis extension command is
nonzero. The pose is generated with the experiment-08 stance perturbation
protocol using RNG seed 104.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "reports" / "upstream-odor-navigation" / "src"
OUT = ROOT / "reports" / "landed-fruit-feeding-13"
BASE_STATE_NPZ = ROOT / "reports" / "bedroom-fruit-joints-04" / "baseline_live" / "switch_state.npz"
BASE_STATE_JSON = ROOT / "reports" / "bedroom-fruit-joints-04" / "baseline_live" / "switch_state.json"
CTRL_DT = 0.0002
PHYS_DT = 0.00005
DURATION_S = 2.2864
FRUIT_CENTER = (90.0, 85.0, (30.0 * 62.0 * 25.0) ** (1.0 / 3.0))
FRUIT_RADIUS = FRUIT_CENTER[2]
DISTAL = ("walker/labrum_left_lower_collision", "walker/labrum_right_lower_collision")
PROXIMAL = ("walker/rostrum_collision", "walker/haustellum_collision")
MOUTH = ("rostrum", "haustellum_abduct", "haustellum", "labrum_left", "labrum_right")
FIXED_LEGS = {"femur_T1_right": 0.80625, "tibia_T1_left": 1.325}
STANCE_JOINTS = ("femur_T1_left", "tibia_T1_left", "femur_T1_right", "tibia_T1_right",
                 "femur_T2_left", "tibia_T2_right")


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
        world.add("geom", name="giant_apple", type="sphere", size=(FRUIT_RADIUS,),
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
    return {i: (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom_{i}")
            for i in range(model.ngeom)}


def fly_geom_ids(model, body):
    root = int(body.physics.bind(body.walker.root_body).element_id)
    parents = np.asarray(model.body_parentid, dtype=int)
    bodies = {root}
    for _ in range(model.nbody):
        bodies.update(i for i, parent in enumerate(parents) if int(parent) in bodies)
    return {i for i, bid in enumerate(model.geom_bodyid) if int(bid) in bodies}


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


def make_pose_checkpoint(body, pose_seed, base_state, state_spec, apple_id, fly_ids, names):
    """Experiment-08 protocol: perturb stance, settle 0.1 s, save exact state."""
    model, data = body.physics.model.ptr, body.physics.data.ptr
    source = json.loads(BASE_STATE_JSON.read_text(encoding="utf-8"))
    mujoco.mj_setState(model, data, base_state, state_spec)
    body.physics.forward()
    rng = np.random.default_rng(pose_seed)
    perturbations = {}
    for name in STANCE_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "walker/" + name)
        qadr = int(model.jnt_qposadr[jid])
        lo, hi = model.jnt_range[jid]
        delta = float(rng.uniform(-0.04, 0.04))
        before = float(data.qpos[qadr])
        data.qpos[qadr] = float(np.clip(before + delta, lo, hi))
        perturbations[name] = {"source_qpos_rad": before, "requested_delta_rad": delta,
                               "perturbed_qpos_rad": float(data.qpos[qadr])}
    # Remove residual joint velocities only at perturbed stance DOFs, then allow
    # the unchanged physical model/controller targets to settle for 0.1 s.
    for name in STANCE_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "walker/" + name)
        data.qvel[int(model.jnt_dofadr[jid])] = 0.0
    body.physics.forward()
    before = apple_contacts(model, data, apple_id, fly_ids, names)
    if not before[1] or any(c["other_geom"] in DISTAL for c in before[2]):
        raise RuntimeError(f"pose {pose_seed} perturbed pre-settle pose lacks leg support or has distal contact")
    held_ctrl = np.asarray(data.ctrl, float).copy()
    for _ in range(500):
        body.paso(held_ctrl)
    after = apple_contacts(model, data, apple_id, fly_ids, names)
    if not after[1]:
        raise RuntimeError(f"pose {pose_seed} settled pose lost apple leg support")
    distal_names = [c["other_geom"] for c in after[2] if c["other_geom"] in DISTAL]
    if distal_names:
        raise RuntimeError(f"pose {pose_seed} settled checkpoint has initial distal contact: {distal_names}")
    state = np.zeros(int(mujoco.mj_stateSize(model, state_spec)), dtype=np.float64)
    mujoco.mj_getState(model, data, state, state_spec)
    root_pos, root_quat = body.pose()
    checkpoint = {
        "pose_seed": pose_seed,
        "source_state": str(BASE_STATE_NPZ.relative_to(ROOT)).replace("\\", "/"),
        "settle_duration_s": 500 * CTRL_DT, "settle_control_ticks": 500,
        "settle_integrator": "Cuerpo.paso (4 dm_control Physics.step substeps per 0.2ms control tick)",
        "seeded_stance_perturbations": perturbations,
        "root_pose": {"xyz_cm": np.asarray(root_pos, float).tolist(),
                      "quat_wxyz": np.asarray(root_quat, float).tolist()},
        "qpos": np.asarray(data.qpos, float).tolist(), "qvel": np.asarray(data.qvel, float).tolist(),
        "ctrl": np.asarray(data.ctrl, float).tolist(), "time_s": float(data.time),
        "supported": bool(after[1]), "apple_contact_geoms": after[3],
        "initial_left_distal_contact": False, "initial_right_distal_contact": False,
        "initial_distal_solver_contact_count": 0,
        "state_vector_size": len(state),
    }
    folder = OUT / f"pose{pose_seed}"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "settled_state.npz", mj_state_integration=state)
    write_json(folder / "settled_state.json", checkpoint)
    return state, checkpoint


def main(extra_conditions=(), head_delta=0.15):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pose-seed", type=int, default=104)
    parser.add_argument("--brain-seed", type=int, default=104)
    parser.add_argument("--environment-seed", type=int, default=0)
    parser.add_argument("--condition", choices=("labrum_zero", "labrum_plus015", *extra_conditions))
    parser.add_argument("--pose-only", action="store_true")
    args = parser.parse_args()
    if not args.pose_only and args.condition is None:
        parser.error("--condition is required unless --pose-only is used")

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
    source_meta = json.loads(BASE_STATE_JSON.read_text(encoding="utf-8"))
    base_state = np.asarray(np.load(BASE_STATE_NPZ)["mj_state_integration"], dtype=float)
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state_size = int(mujoco.mj_stateSize(model, state_spec))
    if state_size != len(base_state):
        raise RuntimeError(f"isolated model state size {state_size} != source integration state {len(base_state)}")
    if model.nq != len(source_meta["qpos"]) or model.nv != len(source_meta["qvel"]):
        raise RuntimeError("isolated model qpos/qvel layout differs from the captured checkpoint")

    pose_folder = OUT / f"pose{args.pose_seed}"
    state_path = pose_folder / "settled_state.npz"
    state_meta_path = pose_folder / "settled_state.json"
    if not state_path.exists():
        state, pose_meta = make_pose_checkpoint(body, args.pose_seed, base_state, state_spec,
                                                apple_id, fly_ids, names)
    else:
        state = np.asarray(np.load(state_path)["mj_state_integration"], dtype=float)
        pose_meta = json.loads(state_meta_path.read_text(encoding="utf-8"))
    if len(state) != state_size:
        raise RuntimeError(f"pose {args.pose_seed} state vector size {len(state)} != model state size {state_size}")
    mujoco.mj_setState(model, data, state, state_spec)
    body.physics.forward()
    np.testing.assert_array_equal(np.asarray(body.physics.data.qpos), np.asarray(pose_meta["qpos"]))
    np.testing.assert_array_equal(np.asarray(body.physics.data.qvel), np.asarray(pose_meta["qvel"]))
    np.testing.assert_array_equal(np.asarray(body.physics.data.ctrl), np.asarray(pose_meta["ctrl"]))
    initial_contact = apple_contacts(model, data, apple_id, fly_ids, names)
    if not initial_contact[1]:
        raise RuntimeError(f"exact pose {args.pose_seed} restored state has no physical apple leg support")
    if any(c["other_geom"] in DISTAL for c in initial_contact[2]):
        raise RuntimeError(f"exact pose {args.pose_seed} restored state begins with distal contact")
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
    model_dir = OUT / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_mjb = model_dir / "landed_fly_apple.mjb"
    model_xml = model_dir / "landed_fly_apple.xml"
    mujoco.mj_saveModel(model, str(model_mjb))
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
        "model_mjb": str(model_mjb.relative_to(ROOT)).replace("\\", "/"),
        "model_xml": str(model_xml.relative_to(ROOT)).replace("\\", "/"),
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
    write_json(pose_folder / "initial_state_verification.json", {
        "source_switch_state": str(BASE_STATE_NPZ.relative_to(ROOT)).replace("\\", "/"),
        "seeded_checkpoint": str(state_path.relative_to(ROOT)).replace("\\", "/"),
        "seeded_checkpoint_sha256": sha256(state_path),
        "source_time_s": source_meta["time_s"], "settled_time_s": pose_meta["time_s"],
        "mode": "COME",
        "integration_state_size": state_size,
        "qpos_qvel_ctrl_restored_exactly": True,
        "apple_leg_support_contact": True,
        "initial_distal_contact": False,
        "apple_contact_geoms": initial_contact[3],
        "seeded_stance_perturbations": pose_meta["seeded_stance_perturbations"],
    })

    if args.pose_only:
        print(json.dumps({"status": "pose_ready", "pose_seed": args.pose_seed,
                          "state_vector_size": state_size, "supported": True,
                          "initial_distal_contact": False,
                          "apple_contact_geoms": initial_contact[3],
                          "settled_time_s": pose_meta["time_s"]}, indent=2), flush=True)
        return

    condition = args.condition
    target_joint = "head_pitch" if condition.startswith("head_pitch_") else "labrum_right"
    angle_enabled = condition != "labrum_zero"
    angle_delta = head_delta if target_joint == "head_pitch" else 0.15
    write_json(OUT / f"{condition}_source_state.json", {
        "source_state": str(state_path.relative_to(ROOT)).replace("\\", "/"),
        "source_state_sha256": sha256(state_path),
        "integrator_hash": integrator_hash,
        "pose_seed": args.pose_seed,
        "brain_seed": args.brain_seed, "environment_rng_seed": args.environment_seed,
        "source_time_s": pose_meta["time_s"], "mode": "COME",
        "integration_state_size": state_size,
        "qpos_qvel_ctrl_restored_exactly": True,
        "apple_leg_support_contact": True,
        "initial_distal_contact": False,
        "initial_mouth_solver_contact_count": 0,
        "apple_contact_geoms": initial_contact[3],
    })
    arm_folder = pose_folder / f"brain{args.brain_seed:03d}_env{args.environment_seed:03d}"
    trial = arm_folder / condition
    trial.mkdir(parents=True, exist_ok=True)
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
    # Policy loads before seeding; environment RNGs are seeded, checkpoint is
    # restored, WPG reset is called, and Cerebro is constructed.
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
    event_rows.append({"sim_time_s": start_time, "elapsed_s": 0.0,
                       "event": "branch_start",
                       "detail": f"pose {args.pose_seed}; brain seed {args.brain_seed}; environment seed {args.environment_seed}; condition {condition}"})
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
        while brain_acc >= 1.0 - 1e-10:
            cb.paso_ms(inputs, tacto=tactile)
            brain_acc -= 1.0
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
        requested_angle_delta = 0.0
        if angle_enabled and ext > 0.0:
            label, requested_angle_delta = target_joint, angle_delta
            aid = joint_act_ids[label]
            lo, hi = model.actuator_ctrlrange[aid]
            before = float(np.clip(ctrl[aid], lo, hi))
            ctrl[aid] = float(np.clip(before + requested_angle_delta, lo, hi))
            interventions.append({"joint": label, "requested_delta_rad": requested_angle_delta,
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
                "requested_delta_rad": float(FIXED_LEGS.get(label, requested_angle_delta if label == target_joint else 0.0)),
            }
        body.paso(ctrl)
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
    write_csv(trial / "trajectory.csv", fields["trajectory.csv"], rows)
    write_csv(trial / "mouth_diagnostics.csv", fields["mouth_diagnostics.csv"], mouth_rows)
    write_csv(trial / "joint_commands.csv", fields["joint_commands.csv"], joint_rows)
    write_csv(trial / "brain_input.csv", fields["brain_input.csv"], brain_rows)
    write_csv(trial / "qpos_100hz.csv", fields["qpos_100hz.csv"], qpos_rows)
    write_csv(trial / "contact_force_log.csv", fields["contact_force_log.csv"], contact_rows)
    write_csv(trial / "events.csv", fields["events.csv"], event_rows)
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
    distal_compressive_ext = [bool(r["distal_union_compressive_during_extension"]) for r in mouth_rows]
    summary = {
        "condition": condition, "duration_requested_s": DURATION_S,
        "duration_simulated_s": float(data.time) - start_time,
        "pose_seed": args.pose_seed, "brain_seed": args.brain_seed,
        "environment_rng_seed": args.environment_seed,
        "source_state_sha256": sha256(state_path),
        "integrator_hash": integrator_hash,
        "mode_start": "COME",
        "brain_init": f"fresh seed-{args.brain_seed} BrainSim with zero neural state at exact pose-{args.pose_seed} checkpoint",
        "state_checkpoint_time_s": start_time, "state_vector_size": state_size,
        "qpos_qvel_ctrl_restored_exactly": True,
        "fixed_leg_corrections_rad": FIXED_LEGS,
        "intervention": {"joint": target_joint, "enabled": angle_enabled,
                         "requested_delta_rad": angle_delta if angle_enabled else 0.0,
                         "applied_only_when_extension_nonzero": True},
        "nonzero_extension_ticks": ext_ticks, "gustatory_brain_ticks": taste_brain_ticks,
        "actual_apple_contact_ticks": body_contact_ticks, "apple_leg_support_ticks": leg_support_ticks,
        "apple_leg_support_fraction": leg_support_ticks / steps,
        "distal_actual_contact_ticks": distal_contact_ticks,
        "distal_compressive_contact_ticks": distal_force_ticks,
        "distal_compressive_during_extension_ticks": distal_force_ext_ticks,
        "distal_compressive_contact_union_s": sum(distal_compressive_ext) * CTRL_DT,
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
    write_json(trial / "summary.json", summary)
    write_json(trial / "settings.json", {
        "condition": condition, "pose_seed": args.pose_seed,
        "brain_seed": args.brain_seed, "environment_rng_seed": args.environment_seed,
        "mode_start": "COME", "state_checkpoint": str(state_path.relative_to(ROOT)).replace("\\", "/"),
        "source_state_sha256": sha256(state_path),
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
        "intervention": {"joint": target_joint, "enabled": angle_enabled,
                         "requested_delta_rad": angle_delta if angle_enabled else 0.0},
        "intervention_application": "after original controllers and fixed leg correction; only when extension_command>0",
        "qpos": "initial state row at elapsed 0; then 100 Hz every 50 control steps",
        "contacts": "actual MuJoCo apple geom ID pairs; positive solver force requires efc_address>=0, contact distance<=0 and normal force>1e-9",
        "external_forces": "none",
    })
    write_json(trial / "run_proof.json", {
        "status": "complete", "condition": condition, "pose_seed": args.pose_seed,
        "brain_seed": args.brain_seed, "environment_rng_seed": args.environment_seed,
        "source_state_sha256": sha256(state_path), "integrator_hash": integrator_hash,
        "state_vector_size": state_size, "exact_restore": True,
        "restored_leg_support": True, "initial_distal_contact": False,
        "nonzero_extension_ticks": ext_ticks, "taste_brain_ticks": taste_brain_ticks,
        "trial_folder": str(trial.relative_to(ROOT)).replace("\\", "/"),
    })
    print(json.dumps({"status": "trial_complete", "condition": condition,
                      "pose_seed": args.pose_seed, "brain_seed": args.brain_seed,
                      "environment_seed": args.environment_seed,
                      "state_vector_size": state_size,
                      "nq": int(model.nq), "nv": int(model.nv), "nu": int(model.nu),
                      "ngeom": int(model.ngeom), "apple_geom_id": apple_id,
                      "support_contacts": initial_contact[3],
                      "duration_s": summary["duration_simulated_s"],
                      "extension_ticks": ext_ticks, "taste_brain_ticks": taste_brain_ticks,
                      "distal_compressive_union_s": summary["distal_compressive_contact_union_s"],
                      "longest_compressive_interval_s": summary["longest_contiguous_distal_compressive_during_extension_s"],
                      "mean_gap_mm": summary["mean_nearer_distal_gap_extension_mm"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
