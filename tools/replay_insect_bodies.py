"""Replay a frozen no-sensory steering trace on FlyBody and a morphology surrogate.

Commands are the archived s347-blank-r1 row commands for the preceding 10 ms
interval (frames[1:] labels intervals [0,.01), ...). No neural model, source,
robot, or target signal is loaded. Each command is held constant for 50 0.2 ms
control ticks, matching the upstream zero-order-hold convention.
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import sys
import warnings

PROJECT = Path(__file__).resolve().parents[1]
UPSTREAM = PROJECT / "reports" / "upstream-odor-navigation"
ARCHIVE = PROJECT / "reports" / "dn30-tuning" / "heldout" / "base" / "angle30" / "s347-blank-r1.json"
OUT = PROJECT / "reports" / "bedroom-body-replay-01"


def main() -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    sys.path.insert(0, str(UPSTREAM / "src"))
    sys.path.insert(0, str(PROJECT / "tools"))
    # Match the policy environment's already established TF compatibility alias.
    import tensorflow.python.framework.type_spec as legacy_type_spec
    sys.modules.setdefault("tensorflow.python.framework.type_spec_registry", legacy_type_spec)
    import numpy as np
    import tensorflow as tf
    import imageio.v2 as imageio
    import mundo_abierto_env as env
    from janelia_policy import load_policy
    from bedroom_public_scene import install_scene

    source = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    meta = source["metadata"]
    dt = 0.0002
    bin_dt = float(meta["dt_s"])
    frames = source["frames"]
    if len(frames) != 201 or abs(float(frames[-1]["t_s"]) - 2.0) > 1e-9:
        raise RuntimeError("expected the complete 2.0 s, 201-frame archive")
    commands = [float(frame["cmd_yaw_rate_rad_s"]) for frame in frames[1:]]
    if len(commands) != 200:
        raise RuntimeError("expected 200 interval commands from frames[1:]")
    install_scene(env)
    env.CTRL_DT = dt
    original_init = env.MundoAbierto.__init__
    morphology = {"fly": "upstream Cuerpo unchanged", "mosquito": "elongated abdomen and proboscis capsules"}

    def make_init(kind):
        def init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            if kind == "mosquito":
                model = self._walker.mjcf_model
                root = self._walker.root_body
                # Engineering-only add-ons, attached to the thorax root. Explicit
                # masses make the nonuniform surrogate change its compiled inertia.
                abdomen_mount = root.add("body", name="surrogate_abdomen_mount", pos=(0, 0, 0))
                abdomen_mount.add("geom", name="surrogate_elongated_abdomen", type="capsule",
                         fromto=(-0.12, 0, 0, -0.62, 0, 0), size=(0.12,), mass=0.0012,
                         rgba=(0.40, 0.24, 0.13, 1), contype=256, conaffinity=0)
                abdomen_mount.add("geom", name="surrogate_proboscis", type="capsule",
                         fromto=(0.10, 0, 0, 0.52, 0, 0), size=(0.018,), mass=0.00008,
                         rgba=(0.18, 0.12, 0.08, 1), contype=0, conaffinity=0)
                # Collision bit 256 is exclusive to the abdomen add-on. Add it
                # only to floor and bedroom set geometry, preserving fly filters.
                ground_names = {g.name for g in self._arena.ground_geoms}
                for geom in self._arena.mjcf_model.worldbody.find_all("geom"):
                    if geom.name in ground_names or geom.name.startswith("bedroom_"):
                        geom.conaffinity = int(geom.conaffinity if geom.conaffinity is not None else 1) | 256
        return init

    original_task_init = env.MundoAbierto.__init__
    original_render = env.Cuerpo.render
    results = {}
    for kind in ("fly", "mosquito"):
        np.random.seed(347)
        tf.random.set_seed(347)
        env.MundoAbierto.__init__ = make_init(kind)
        run = OUT / kind
        run.mkdir(parents=True, exist_ok=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            body = env.Cuerpo(food_positions=())
            policy = load_policy("flight")
            ghost = env.Fantasma([0., 0.], 0., 1., pitch_deg=-env.BODY_PITCH)
            body.despegar(v_fwd=10., z_salto=1., vz=0.)
            # Keep the upstream launch posture and set the common 1 cm origin.
            body.walker.set_pose(body.physics, np.array([0., 0., 1.]), env.quat_heading(0., -env.BODY_PITCH))
            body.walker.set_velocity(body.physics, np.array([10., 0., 0.]))
            body.physics.forward()
            root_id = int(body.physics.bind(body.walker.root_body).element_id)
            parents = np.asarray(body.physics.model.body_parentid)
            subtree = {root_id}
            for _ in range(body.physics.model.nbody):
                subtree.update(i for i, parent in enumerate(parents) if int(parent) in subtree)
            # MuJoCo model mass/inertia use the MJCF's native g and cm scales here.
            mass_g = float(np.asarray(body.physics.model.body_mass)[list(subtree)].sum())
            inertia_g_cm2 = np.asarray(body.physics.model.body_inertia[root_id], dtype=float).tolist()
            ground_ids = {int(body.physics.bind(g).element_id) for g in body.task._arena.ground_geoms}
            ground_names = {int(body.physics.bind(g).element_id): g.name for g in body.task._arena.ground_geoms}
            model = body.physics.model
            walker_geom_ids = [i for i, body_id in enumerate(model.geom_bodyid)
                               if int(body_id) in subtree and not str(model.id2name(i, "geom") or "").endswith("surrogate_proboscis")
                               and not str(model.id2name(i, "geom") or "").endswith("surrogate_elongated_abdomen")]
            if kind == "mosquito" and any(int(model.geom_conaffinity[i]) & 256 for i in walker_geom_ids):
                raise RuntimeError("dedicated collision bit leaked onto an upstream walker geom")
            if kind == "mosquito" and not all(int(model.geom_conaffinity[i]) & 256 for i in ground_ids):
                raise RuntimeError("dedicated surrogate collision bit is missing from the floor")
            compiled_inertials = []
            for bid in subtree:
                bname = str(model.id2name(bid, "body") or "")
                if bname.endswith("surrogate_abdomen_mount") or bid == root_id:
                    compiled_inertials.append({"body": bname, "mass_g": float(model.body_mass[bid]),
                                               "inertia_g_cm2": np.asarray(model.body_inertia[bid], dtype=float).tolist()})
            geom_facts = [{"name": name, "declared_mass_g": float(body.walker.mjcf_model.find("geom", name).mass),
                           "declared_size_cm": [float(x) for x in body.walker.mjcf_model.find("geom", name).size]}
                          for name in ("surrogate_elongated_abdomen", "surrogate_proboscis")
                          if body.walker.mjcf_model.find("geom", name) is not None]
            rows, frames_out = [], []
            act = body.ctrl_base()
            max_abs_yaw_error = 0.
            first_ground_contact = None
            first_surrogate_self_contact = None
            def append_row(sim_time, ci):
                nonlocal first_ground_contact
                pos, quat = body.pose()
                yaw = body.heading()
                xmat = np.asarray(body.physics.bind(body.walker.root_body).xmat).reshape(3, 3)
                pitch = math.asin(float(np.clip(-xmat[2, 0], -1, 1)))
                roll = math.atan2(float(xmat[2, 1]), float(xmat[2, 2]))
                grounded = False
                for cidx in range(body.physics.data.ncon):
                    c = body.physics.data.contact[cidx]
                    if c.geom1 in ground_ids or c.geom2 in ground_ids:
                        grounded = True
                cmd = commands[min(ci, 199)]
                rows.append([sim_time, ci, cmd, *[float(v) * .01 for v in pos],
                             *[float(v) for v in quat], roll, pitch, yaw, grounded,
                             float(body.thorax_height()) * .01])
                return yaw
            append_row(0., 0)
            frames_out.append(body.render("walker/track1", 640, 480))
            for k in range(10000):
                t = k * dt
                ci = min(k // 50, 199)
                cmd = commands[ci]
                ref = ghost.futuro(6, dt, 10., cmd)
                observation = body.obs_volar(ref)
                fly_act = policy(observation, deterministic=True)
                body.alas_volando(act, fly_act[:11], float(fly_act[11]))
                body.patas_retraidas(act)
                body.paso(act)
                # Record first body/surrogate contact event at the 0.2 ms tick
                # resolution, so a collision before the next CSV sample is visible.
                for cidx in range(body.physics.data.ncon):
                    c = body.physics.data.contact[cidx]
                    n1 = body.physics.model.id2name(c.geom1, "geom")
                    n2 = body.physics.model.id2name(c.geom2, "geom")
                    if first_ground_contact is None and (c.geom1 in ground_ids or c.geom2 in ground_ids):
                        first_ground_contact = {"time_s": (k + 1) * dt,
                            "ground_geom": ground_names.get(int(c.geom1), ground_names.get(int(c.geom2))),
                            "other_geom": n2 if c.geom1 in ground_ids else n1}
                    if (kind == "mosquito" and first_surrogate_self_contact is None
                            and ((n1 and "surrogate_" in n1 and n2 and n2.startswith("walker/"))
                                 or (n2 and "surrogate_" in n2 and n1 and n1.startswith("walker/")))):
                        first_surrogate_self_contact = {"time_s": (k + 1) * dt, "geom1": n1, "geom2": n2}
                if (k + 1) % 50 == 0:
                    # A sample at a knot reports the command that just acted in
                    # the preceding interval, matching the archive row timestamp.
                    yaw = append_row(t + dt, min((k + 1) // 50 - 1, 199))
                    max_abs_yaw_error = max(max_abs_yaw_error, abs(math.atan2(math.sin(yaw-ghost.yaw), math.cos(yaw-ghost.yaw))))
                if (k + 1) % 200 == 0:
                    frames_out.append(body.render("walker/track1", 640, 480))
            body.render = original_render.__get__(body, env.Cuerpo)
            with (run / "trajectory.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["sim_time_s", "command_index", "cmd_yaw_rate_rad_s", "x_m", "y_m", "z_m",
                            "quat_w", "quat_x", "quat_y", "quat_z", "roll_rad", "pitch_rad", "yaw_rad",
                            "grounded", "thorax_height_m"])
                w.writerows(rows)
            imageio.mimsave(run / "close.mp4", frames_out, fps=25, codec="h264_nvenc")
            result = {"kind": kind, "seed": 347, "archive": str(ARCHIVE.relative_to(PROJECT)),
                      "archive_frames": len(frames), "interval_commands": len(commands),
                      "duration_s": 2.0, "physics_dt_s": env.PHYS_DT, "control_dt_s": dt,
                      "command_hold_s": bin_dt, "command_hold_policy": "zero-order hold; archive row at t=.01 labels preceding [0,.01) interval; frames[1:]",
                      "integrated_command_yaw_rad": float(sum(commands) * bin_dt),
                      "source_target_robot_online_sensors": False, "command_indexing": "floor(t/0.01), clamped 0..199",
                      "speed_m_s": .1, "initial_pose_m_rad": [0,0,.01,0],
                      "initial_velocity_m_s": [.1,0,0], "altitude_reference_m": .01,
                      "compiled_walker_subtree_mass_g": mass_g,
                      "compiled_walker_subtree_mass_kg": mass_g / 1000.0,
                      "root_body_inertia_g_cm2": inertia_g_cm2,
                      "root_body_inertia_kg_m2": [v * 1e-7 for v in inertia_g_cm2],
                      "compiled_root_and_surrogate_inertials": compiled_inertials,
                      "surrogate_collision_filter": "abdomen bit 256 collides with floor/bedroom set only; proboscis is non-colliding; upstream walker collision filters unchanged",
                      "ground_geom_names": list(ground_names.values()),
                      "first_ground_contact": first_ground_contact,
                      "first_surrogate_self_contact": first_surrogate_self_contact,
                      "surrogate_geoms": geom_facts, "yaw_tracking_error_max_rad": max_abs_yaw_error,
                      "grounded_final": rows[-1][13], "samples": len(rows),
                      "warnings": [str(w.message) for w in caught], "video": "close.mp4",
                      "provenance": "FlyBody upstream Cuerpo + upstream flight policy, deterministic mean action; mosquito body geometry is a mechanical engineering surrogate, no fitted biological parameters"}
            (run / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            results[kind] = result
            body.close = getattr(body, "close", lambda: None)
            body.env.close()
        print(f"{kind}: {len(rows)} samples; mass={mass_g:.6g} g; yaw error max={max_abs_yaw_error:.4g} rad", flush=True)
    env.MundoAbierto.__init__ = original_task_init
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
