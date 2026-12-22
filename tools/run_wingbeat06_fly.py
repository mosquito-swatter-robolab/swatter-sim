"""Flybody physical wing-control replay for the wingbeat-06 tape."""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
UPSTREAM = PROJECT / "reports" / "upstream-odor-navigation"
ARCHIVE = PROJECT / "reports" / "dn30-tuning" / "heldout" / "base" / "angle30" / "s347-blank-r1.json"
OUT = PROJECT / "reports" / "mosquito-wingbeat-06" / "fly" / "active"


def main():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    sys.path.insert(0, str(UPSTREAM / "src"))
    import tensorflow.python.framework.type_spec as legacy_type_spec
    sys.modules.setdefault("tensorflow.python.framework.type_spec_registry", legacy_type_spec)
    import numpy as np
    import tensorflow as tf
    import mundo_abierto_env as env
    from janelia_policy import load_policy

    tape = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    frames = tape["frames"]
    dt = 0.0002
    hold_steps = 50
    commands = [float(row["cmd_yaw_rate_rad_s"]) for row in frames[1:]]
    if len(frames) != 201 or len(commands) != 200 or abs(float(frames[-1]["t_s"]) - 2.) > 1e-9:
        raise RuntimeError("Expected seed-347 archive with 201 frames over 2 s")
    np.random.seed(347)
    tf.random.set_seed(347)
    env.CTRL_DT = dt
    body = env.Cuerpo(food_positions=())
    policy = load_policy("flight")
    ghost = env.Fantasma([0., 0.], 0., 1., pitch_deg=-env.BODY_PITCH)
    body.despegar(v_fwd=10., z_salto=1., vz=0.)
    # The common comparison origin/speed; only applied at t=0.
    body.walker.set_pose(body.physics, np.array([0., 0., 1.]), env.quat_heading(0., -env.BODY_PITCH))
    body.walker.set_velocity(body.physics, np.array([10., 0., 0.]))
    body.physics.forward()

    physics = body.physics
    model = physics.model
    free_joints = [j for j in range(model.njnt) if int(model.jnt_type[j]) == 0]
    if len(free_joints) != 1:
        raise RuntimeError(f"Expected one free root joint, got {len(free_joints)}")
    root_joint = free_joints[0]
    qadr = int(model.jnt_qposadr[root_joint])
    joint_specs = []
    for j in range(model.njnt):
        name = model.id2name(j, "joint") or f"joint_{j}"
        typ = int(model.jnt_type[j])
        qa = int(model.jnt_qposadr[j])
        size = 7 if typ == 0 else 4 if typ == 1 else 1 if typ in (2, 3) else 0
        if size:
            joint_specs.extend((f"joint_qpos__{name}__{k}", qa + k) for k in range(size))
    root_id = int(physics.bind(body.walker.root_body).element_id)
    actuator_names = [a.name for a in body.walker.actuators]
    rows = []
    wrench_max = 0.0
    first_contact = None

    def append(t, command_index):
        p, quat = body.pose()
        mat = np.asarray(physics.bind(body.walker.root_body).xmat).reshape(3, 3)
        yaw = math.atan2(2 * (quat[0] * quat[3] + quat[1] * quat[2]),
                         1 - 2 * (quat[2] ** 2 + quat[3] ** 2))
        pitch = math.asin(float(np.clip(-mat[2, 0], -1, 1)))
        roll = math.atan2(float(mat[2, 1]), float(mat[2, 2]))
        qpos = np.asarray(physics.data.qpos)
        command = commands[min(command_index, 199)]
        rows.append([t, command_index, command, *[float(x) * .01 for x in p],
                     *[float(x) for x in quat], roll, pitch, yaw,
                     *[float(qpos[a]) for _, a in joint_specs]])

    append(0., 0)
    act = body.ctrl_base()
    for k in range(10000):
        ci = min(k // hold_steps, 199)
        ref = ghost.futuro(6, dt, 10., commands[ci])
        obs = body.obs_volar(ref)
        fly_act = policy(obs, deterministic=True)
        body.alas_volando(act, fly_act[:11], float(fly_act[11]))
        body.patas_retraidas(act)
        body.paso(act)
        # Native body has no externally applied force/torque; check every tick.
        ext = max(float(np.max(np.abs(physics.data.xfrc_applied))),
                  float(np.max(np.abs(physics.data.qfrc_applied))))
        wrench_max = max(wrench_max, ext)
        if ext != 0.:
            raise RuntimeError(f"External wrench detected at tick {k}: {ext}")
        if first_contact is None:
            for cidx in range(physics.data.ncon):
                c = physics.data.contact[cidx]
                if c.geom1 in {int(physics.bind(g).element_id) for g in body.task._arena.ground_geoms} or c.geom2 in {int(physics.bind(g).element_id) for g in body.task._arena.ground_geoms}:
                    first_contact = (k + 1) * dt
                    break
        if (k + 1) % hold_steps == 0:
            append((k + 1) * dt, ci)

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "trajectory.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sim_time_s", "command_index", "cmd_yaw_rate_rad_s", "x_m", "y_m", "z_m",
                    "quat_w", "quat_x", "quat_y", "quat_z", "roll_rad", "pitch_rad", "yaw_rad",
                    *[n for n, _ in joint_specs]])
        w.writerows(rows)
    result = {
        "experiment": "mosquito-wingbeat-06 Flybody comparison",
        "seed": 347, "archive": str(ARCHIVE.relative_to(PROJECT)),
        "archive_frames": len(frames), "command_intervals": len(commands),
        "command_source": "frames[1:] cmd_yaw_rate_rad_s; each archive row labels preceding 10 ms interval",
        "command_hold_s": .01, "command_hold_policy": "zero-order hold, 50 native 0.2 ms steps per tape command",
        "duration_s": 2.0, "physics_dt_s": env.PHYS_DT, "control_dt_s": dt,
        "initial_position_m": [0., 0., .01], "initial_yaw_rad": 0., "initial_forward_speed_m_s": .1,
        "policy": "upstream pretrained Janelia flight policy, deterministic mean action",
        "wing_actuation": "upstream Cuerpo.alas_volando and WingBeatPatternGenerator; native Flybody wing actuators",
        "body_dynamics": "MuJoCo free-root body; body.paso advances physics; tape affects policy reference observation only",
        "reference_generator": "Fantasma generates future reference poses for policy observation; never writes body pose/qpos",
        "external_body_wrench": "none; xfrc_applied and qfrc_applied checked every control tick",
        "max_abs_external_wrench": wrench_max,
        "root_joint_name": model.id2name(root_joint, "joint"), "root_joint_qpos_adr": qadr,
        "joint_state_columns": "joint_qpos__<MuJoCo joint name>__<component>, actual model.data.qpos values",
        "position_units": "m", "quaternion_order": "wxyz", "body native length scale": "Flybody upstream centimeters converted to meters in position columns",
        "first_ground_contact_s": first_contact,
        "samples": len(rows), "actuator_names": actuator_names,
        "odor_robot_or_target": False,
        "qualification": "This is an upstream Drosophila FlyBody morphology/control comparison, not mosquito morphology. Policy uses a reference-tracking observation; physical heading is free and arises from simulated wing/body dynamics. WPG is the upstream approximate pattern generator.",
        "renderer_schema": "CSV 0.01 s samples; trajectory xyz meters + root quat wxyz + all actual generalized joint qpos columns, sufficient to reconstruct articulated state against upstream Flybody MJCF.",
    }
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"summary": result, "final_row": rows[-1][:14]}, indent=2))
    body.env.close()


if __name__ == "__main__":
    main()
